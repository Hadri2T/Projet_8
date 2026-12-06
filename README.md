# Prêt à Dépenser — Mise en production du modèle de scoring crédit

Mise en production du modèle de scoring développé et versionné avec MLflow lors du projet précédent (*Initiez-vous au MLOps, partie 1*). Le modèle prédit la probabilité qu'un client ne rembourse pas son crédit, puis décide d'accorder ou de refuser la demande.

**API en ligne** : https://scoring-api-latest-shx9.onrender.com/docs. Elle est hébergée sur l'offre gratuite de Render : après 15 minutes sans requête, la première réponse peut prendre environ une minute.

Livrables prévus : API de prédiction, tests automatisés, conteneurisation Docker, pipeline CI/CD, stockage des données de production, analyse du data drift, dashboard de monitoring et optimisation du temps d'inférence.

## Structure du dépôt

```
├── model/              # Modèle champion exporté du model registry MLflow
├── src/
│   ├── predict.py      # Script d'inférence (chargement du modèle + prédiction)
│   ├── api.py          # API FastAPI qui expose le modèle
│   └── database.py     # Stockage des appels en base (PostgreSQL / SQLite)
├── notebooks/
│   ├── 01_entrainement_modele_projet6.ipynb   # Notebook d'entraînement d'origine (Projet 6)
│   ├── 02_analyse_drift_monitoring.ipynb      # Analyse du data drift et rapport de monitoring
│   └── 03_optimisation_performances.ipynb     # Rapport d'optimisation des performances (étape 4)
├── dashboard/
│   └── app.py          # Dashboard Streamlit de monitoring (calculs faits en SQL)
├── scripts/
│   ├── simulation_trafic.py  # Simulation de trafic de production vers l'API déployée
│   ├── mesure_inference.py   # Mesure et profilage du temps d'inférence (avant / après optimisation)
│   └── mesure_docker.py      # Mesure de l'image Docker avec un CPU et une mémoire limités (simulation de Render)
├── examples/
│   └── client_exemple.json   # Exemple de client au format attendu
├── tests/
│   ├── test_predict.py # Tests unitaires du script d'inférence
│   ├── test_api.py     # Tests d'intégration de l'API (cas valides et cas d'erreur)
│   └── test_stockage.py # Tests du stockage des appels
├── .github/workflows/
│   └── ci-cd.yml       # Pipeline CI/CD : tests → image Docker → déploiement
├── Dockerfile            # Image de l'API (production)
├── docker-compose.yml    # API + base PostgreSQL en local, chacune dans son conteneur
├── requirements.txt          # Dépendances de l'API (production)
├── requirements-dev.txt      # + dépendances de test
└── requirements-analyse.txt  # + dépendances de l'analyse (Evidently, matplotlib, Jupyter, Streamlit)
```

## Le modèle

| Élément | Valeur |
|---|---|
| Algorithme | LightGBM (`class_weight='balanced'`, 200 arbres, 15 feuilles) |
| Pipeline | Imputation des valeurs manquantes (`HomeCreditImputer`) + LightGBM |
| Origine | Model registry MLflow : `home_credit_scoring`, version 1, alias `champion` |
| Entrées | 215 variables (données de la demande + historique agrégé des crédits passés) |
| AUC (validation) | 0.785 |
| Seuil de décision | 0.50, optimisé pour minimiser le coût métier `10 × FN + FP` |

Un faux négatif (mauvais payeur accepté) coûte 10 fois plus cher à la banque qu'un faux positif (bon client refusé). Le seuil est donc choisi en fonction de ce coût, et non de l'accuracy.

Les valeurs manquantes sont acceptées : le pipeline les impute lui-même (0 si pas d'historique externe, sinon médiane du profil revenu × statut familial).

## Installation

Python 3.12 est requis, c'est la version utilisée à l'entraînement.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer l'API

```bash
uvicorn src.api:app --reload
```

Les appels à `/predict` sont alors enregistrés dans un fichier SQLite local, `logs_local.db`.

Pour les enregistrer dans la base PostgreSQL de production :
1. Créez un fichier `.env` à la racine, contenant la ligne `DATABASE_URL=postgresql://...`. Ce fichier n'est jamais versionné.
2. Lancez l'API avec :

```bash
pip install -r requirements-dev.txt   # contient python-dotenv, nécessaire pour --env-file
uvicorn src.api:app --reload --env-file .env
```

La documentation interactive (Swagger) est disponible sur http://127.0.0.1:8000/docs. Le client d'exemple y est pré-rempli : il suffit de cliquer sur *Try it out* puis *Execute*.

**Clé d'API** : si la variable d'environnement `API_KEY` est définie (c'est le cas sur Render), `/predict` exige cette clé dans l'en-tête `X-API-Key`, sinon il répond 401. Dans Swagger, cliquer sur *Authorize* et saisir la clé. Avec curl, ajouter `-H "X-API-Key: <clé>"`. Sans variable `API_KEY` (poste local, tests), l'API reste ouverte.

| Route | Méthode | Rôle |
|---|---|---|
| `/` | GET | Message d'accueil |
| `/health` | GET | Vérifie que l'API répond et indique ce qui tourne : `{"status": "ok", "version_api": "805742a", "version_modele": "home_credit_scoring-v1"}` |
| `/predict` | POST | Score un client |

Exemple avec curl :

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/client_exemple.json
# {"probabilite_defaut":0.361,"decision":"accorde","seuil":0.5}
```

### Données attendues et gestion des erreurs

Le client est envoyé en JSON au format `{nom_variable: valeur}`, avec les 215 variables du modèle.

- **Champs obligatoires** : `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_INCOME_TOTAL` (strictement positifs) et `DAYS_BIRTH` (âge en jours compté négativement, entre 18 et 100 ans). Ces champs sont toujours renseignés dans les données d'entraînement. Sans eux, on refuse de scorer.
- **Champs facultatifs** : toutes les autres variables. Une variable absente ou à `null` est considérée comme manquante et imputée par le modèle. Les scores `EXT_SOURCE_1/2/3` doivent être compris entre 0 et 1.

| Code | Cas |
|---|---|
| 200 | Prédiction réussie |
| 422 | Données invalides : champ obligatoire manquant, valeur hors plage, texte au lieu d'un nombre, valeur infinie ou NaN (une valeur manquante s'envoie avec `null`), variable inconnue. Le message indique le champ en cause. |
| 500 | Erreur inattendue pendant la prédiction |

Exemple de réponse 422 quand `AMT_CREDIT` manque :

```json
{"detail": [{"type": "missing", "loc": ["body", "AMT_CREDIT"], "msg": "Field required"}]}
```

## Lancer l'API avec Docker

```bash
docker build -t scoring-api .
docker run -p 7860:7860 scoring-api                  # appels enregistrés en SQLite dans le conteneur
docker run -p 7860:7860 --env-file .env scoring-api  # appels enregistrés dans PostgreSQL (Neon)
```

L'API est alors disponible sur http://localhost:7860/docs.

L'image ne contient que ce qui est nécessaire pour faire tourner l'API : le code `src/`, le modèle `model/` et le client d'exemple. Les notebooks, les tests et les outils de test en sont exclus.
- **Python 3.12**, comme à l'entraînement.
- **`libgomp1`** est ajoutée, car LightGBM en a besoin.
- L'API tourne avec un **utilisateur sans droits administrateur**.
- Un **contrôle de santé** Docker appelle `/health` toutes les 30 secondes.
- Les **suites de tests des bibliothèques** (pandas, scipy, numpy, scikit-learn…) sont supprimées dans la même instruction que leur installation. Elles pesaient 145 Mo et ne servent jamais en production.
- Les bibliothèques de calcul utilisent **un seul fil** (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Le conteneur voit tous les cœurs de la machine, alors que Render ne lui en accorde qu'un dixième.

Mesures en local : image de 651 Mo (144 Mo à télécharger), environ 120 Mo de RAM, environ 3 ms par requête.

## Lancer l'API et sa base de données avec Docker Compose

[docker-compose.yml](docker-compose.yml) lance **deux conteneurs reliés entre eux** : l'API et une base PostgreSQL. Tout l'environnement de production tourne ainsi en local, sans dépendre de Neon.

```
        localhost:8765                localhost:5433
              │                             │
     ┌────────▼────────┐           ┌────────▼────────┐
     │       api       │ ────────► │       db        │
     │ (notre image)   │  db:5432  │  PostgreSQL 18  │
     └─────────────────┘           └────────┬────────┘
                                   volume "pgdata" (données conservées)
```

**1. Créer le mot de passe de la base** dans le fichier `.env`, qui n'est jamais publié :

```bash
echo "POSTGRES_PASSWORD=$(openssl rand -hex 16)" >> .env
```

**2. Lancer et arrêter :**

```bash
docker compose up --build -d   # construit l'image de l'API et démarre les deux conteneurs
docker compose ps              # les deux services doivent être "healthy"
docker compose down            # arrête les conteneurs (les données sont conservées)
docker compose down -v         # arrête et efface les données
```

**3. Deux accès séparés :**
- **l'API** sur http://localhost:8765/docs :
  ```bash
  curl -X POST http://localhost:8765/predict -H "Content-Type: application/json" -d @examples/client_exemple.json
  ```
- **la base**, directement en SQL, sur le port 5433 :
  ```bash
  psql -h localhost -p 5433 -U scoring -d scoring -c "SELECT id, date_appel, statut_http, probabilite_defaut, decision FROM predictions;"
  ```

**Fonctionnement :**
- Sur le réseau créé par Compose, l'API joint la base par **son nom de service, `db`**. À l'intérieur d'un conteneur, `localhost` désigne le conteneur lui-même.
- L'API ne démarre qu'une fois la base prête, grâce au contrôle de santé `pg_isready` et à `depends_on: condition: service_healthy`. Elle crée alors la table `predictions` si elle n'existe pas encore.
- Les données sont rangées dans un **volume Docker**. Elles survivent à `docker compose down` et ne sont effacées que par `down -v`.
- Le port 5433 est utilisé côté Mac, car 5432 est souvent déjà pris par un PostgreSQL installé localement.
- En production, rien ne change : Render lance la même image, qui écrit dans Neon.

Mesure en local : une écriture en base prend environ **5 ms** quand la base est dans le conteneur voisin.

## Lancer les tests

```bash
pip install -r requirements-dev.txt
pytest --cov=src
```

Il y a 48 tests, avec 95 % de couverture du code. Ils écrivent dans une base SQLite temporaire, jamais dans la base de production.
- **Script d'inférence** : prédiction de référence sur le client d'exemple (0.361), probabilité entre 0 et 1, respect du seuil, imputation des variables manquantes, prédiction de plusieurs clients à la fois, imputation optimisée identique à celle du Projet 6.
- **API, cas valides** : `/health`, client complet, client réduit aux champs obligatoires, valeurs `null` sur les champs facultatifs.
- **API, cas d'erreur** :
  - données manquantes : chaque champ obligatoire absent ou à `null`, client vide ;
  - valeurs hors plage : âge positif, trop jeune ou trop vieux, revenu, crédit ou annuité nuls ou négatifs, score externe hors de [0, 1] ;
  - types incorrects : texte au lieu d'un nombre, valeur infinie ou NaN, variable inconnue, JSON mal formé ;
  - erreur interne du modèle, qui doit renvoyer une 500 explicite.
- **Stockage** :
  - un appel réussi est enregistré avec les bonnes valeurs ;
  - seules les variables renseignées sont stockées ;
  - les erreurs 422 et 500 sont enregistrées ;
  - `/health` n'est pas enregistré ;
  - une base en panne n'empêche pas l'API de répondre ;
  - la réponse est entièrement envoyée au client **avant** l'écriture en base ;
  - des délais maximaux sont appliqués aux connexions PostgreSQL.

## Stockage des données de production

Chaque appel à `/predict`, réussi ou en erreur, est enregistré dans une base **PostgreSQL hébergée sur [Neon](https://neon.tech)**, région Frankfurt. La base est séparée de l'API : les données survivent aux redéploiements et aux mises en veille de Render. Elle est aussi accessible depuis l'extérieur, ce qui permet d'analyser le drift et d'alimenter le dashboard en continu.

Table `predictions` :

| Colonne | Contenu |
|---|---|
| `date_appel` | Date et heure de l'appel (UTC) |
| `statut_http` | 200 (succès), 422 (données invalides) ou 500 (erreur interne) |
| `latence_ms` | Temps total pour produire la réponse : validation + modèle |
| `inference_ms` | Temps du modèle seul |
| `entrees` | Variables envoyées par le client, au format JSON. Seules celles renseignées sont stockées. |
| `probabilite_defaut`, `decision` | Sortie du modèle |
| `erreur` | Champs en cause pour une 422, message pour une 500 |
| `version` | Version de l'API : hash du commit qui a traité l'appel, inscrit dans l'image Docker par la CI |
| `version_modele` | Version du modèle qui a calculé le score : nom et version dans le registry MLflow (`home_credit_scoring-v1`) |

- **Base choisie par `DATABASE_URL`** : sur Render, cette variable est rangée dans les variables d'environnement du service ; en local, elle est dans le fichier `.env`. Si elle est absente, l'API écrit dans un fichier SQLite local.
- **Évolution de la table** : la table est créée au démarrage de l'API si elle n'existe pas. Pour une colonne ajoutée après coup, comme `version_modele`, l'API lance aussi `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, qui ne fait rien si la colonne existe déjà. Les appels enregistrés avant l'ajout de la colonne ont été complétés avec `home_credit_scoring-v1`, le seul modèle jamais déployé. Pour des changements plus nombreux, on utiliserait un outil de migration comme Alembic.
- **Écriture en tâche de fond** : l'appel est écrit en base juste **après** l'envoi de la réponse. Le client n'attend donc pas la base.
- **Robustesse** : si la base est injoignable, l'API répond quand même et signale le problème dans ses logs. Si l'API s'arrête brutalement entre l'envoi de la réponse et l'écriture, cette ligne est perdue : c'est acceptable pour du monitoring.
- **Délais maximaux vers la base** : 10 s pour se connecter (`connect_timeout`), 10 s quand le réseau ne répond plus en pleine requête (`tcp_user_timeout`), 10 s pour obtenir une connexion libre (`pool_timeout`). Sans eux, une écriture sur un réseau coupé resterait bloquée jusqu'à environ 15 minutes (réglage TCP par défaut de Linux), et les threads bloqués finiraient par manquer à l'API. Testé avec Docker Compose en coupant le réseau de la base : l'API répond toujours en moins de 40 ms, l'écriture la plus longue échoue au bout de 10,4 s, puis tout repart au retour du réseau.
- **Logs structurés** : en plus de la base, chaque appel produit une ligne JSON dans les logs de l'API, visibles dans l'onglet *Logs* de Render. Cette ligne contient tout, sauf les variables du client.
- **RGPD** : aucun identifiant client n'est stocké, et les données restent dans l'Union européenne.
### Simulation de trafic de production

L'API n'ayant pas encore de vrais utilisateurs, le script `scripts/simulation_trafic.py` simule leur arrivée. Il envoie à l'API en ligne des clients du jeu de test Kaggle : des clients jamais vus par le modèle, dont on ne sait pas s'ils ont remboursé, comme de vraies nouvelles demandes.

1. **Vague normale** : 2 000 clients tels quels.
2. **Vague de dérive** : 1 000 clients reflétant le scénario d'une campagne qui attire une clientèle plus jeune. Ils ont moins de 35 ans, et leurs montants de crédit et d'annuité sont augmentés de 30 %. Ce drift volontaire permet de vérifier que l'analyse le détecte.
3. **Requêtes invalides** : environ 2 % dans chaque vague (champ oublié, valeur impossible, texte au lieu d'un nombre), pour alimenter le suivi du taux d'erreur.

```bash
pip install -r requirements-dev.txt
python scripts/simulation_trafic.py             # vers l'API Render (environ 20 min)
python scripts/simulation_trafic.py --help      # options : adresse, nombre de clients, parallélisme...
```

Le script lit le jeu de données préparé au projet précédent, dans `data/prepared_dataset.parquet`. Ce fichier n'est pas versionné.

- **Volume** : 3 000 appels occupent 9 Mo, soit environ 3 Ko par appel, car PostgreSQL compresse le JSON. Sans les valeurs manquantes, les variables d'un client pèsent environ 30 % de moins. L'offre gratuite de Neon (0,5 Go) permet donc de l'ordre de 150 000 appels.

## Dashboard de monitoring

Le dashboard Streamlit [dashboard/app.py](dashboard/app.py) sert au **suivi rapide** de la production. **Toutes ses valeurs sont calculées par la base de données, avec des requêtes SQL** (PostgreSQL) : Python se contente d'afficher le résultat. Sous chaque bloc, « Voir la requête SQL » montre la requête utilisée.

```bash
pip install -r requirements-analyse.txt
streamlit run dashboard/app.py      # puis http://localhost:8501
```

**Le menu de gauche** permet de choisir :
- **la base** : *Production (Neon)*, qui contient les appels reçus par l'API sur Render (il faut `DATABASE_URL` dans `.env`), ou *Local (Docker Compose)*, qui demande d'avoir lancé `docker compose up -d` ;
- **les versions de l'API** à afficher. Chaque version correspond au hash du commit qui a produit les réponses.

Les résultats des requêtes sont gardés en mémoire 60 secondes. Le dashboard ne fait que lire la base et n'affiche que des agrégats, jamais le dossier d'un client.

| Bloc | Contenu | Comment le lire |
|---|---|---|
| 1. Chiffres clés et alertes | Appels, taux d'erreur, erreurs 500, latence p95, temps d'inférence médian, taux de refus | Chaque indicateur porte la mention **OK** ou **Alerte**. Les seuils sont ceux du tableau d'alertes ci-dessous. |
| 2. Comparaison des versions | Les mêmes indicateurs, une colonne par version de l'API, avec le modèle qui l'a servie | On y lit l'effet d'un changement de code ou de modèle. Par exemple, la latence p95 passe de 4,6 s (`7a8c3f1`) à 0,6 s (`2fb5352`) avec le même modèle `home_credit_scoring-v1` : le gain vient donc du code. |
| 3. Latence et temps d'inférence | p95 minute par minute, une courbe par version | Les versions ont tourné à des dates différentes. Pour les comparer sur le même graphique, l'axe compte les minutes depuis le premier appel de chaque version. |
| 4. Distribution des scores | Part des clients par tranche de probabilité, une courbe par version | Si les scores se déplacent vers la droite, au-delà du seuil de 0,5, il y aura plus de refus. |
| 5. Dérive des données d'entrée | Médiane de l'âge, du montant du crédit, de `PAYMENT_RATE` ou de `EXT_SOURCE_2`, minute par minute, face à la médiane du jeu de validation | Un écart durable signale que la population a changé. Sur le trafic simulé, l'âge médian tombe de 43 à 29 ans au début de la campagne. |
| 6. Erreurs | Appels par code HTTP, erreurs 422 par champ en cause | Si un même champ revient sans cesse, une application cliente envoie des données mal formées. |

Le dashboard **complète** le notebook d'analyse sans le remplacer. Il sert au suivi au quotidien, tandis que le notebook fait l'analyse statistique complète de la dérive, sur les 215 variables, avec Evidently.

## Analyse du data drift et monitoring

Le notebook [notebooks/02_analyse_drift_monitoring.ipynb](notebooks/02_analyse_drift_monitoring.ipynb) relit les appels stockés dans la base de production et les analyse automatiquement. Il peut être relancé à tout moment pour obtenir un rapport à jour.

### Lancer l'analyse

```bash
pip install -r requirements-analyse.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/02_analyse_drift_monitoring.ipynb
```

On peut aussi l'exécuter cellule par cellule dans VS Code ou Jupyter. Il faut :
- le fichier `.env`, qui contient `DATABASE_URL` ;
- le jeu de données `data/prepared_dataset.parquet`, qui sert de référence.

Le notebook génère aussi deux rapports Evidently interactifs, `reports/drift_periode_1.html` et `reports/drift_periode_2.html`. Ils ne sont pas versionnés (18 Mo chacun) : il suffit de relancer le notebook pour les régénérer.

### Ce que contient le rapport

| Partie | Contenu |
|---|---|
| Monitoring opérationnel | Volume d'appels, taux d'erreur par champ en cause, latence et temps d'inférence (médiane, p95), latence dans le temps |
| Suivi des prédictions | Distribution des scores, score moyen et taux de refus, comparés à la référence |
| Data drift | Pour chacune des 215 variables, comparaison de la production avec la référence (Evidently), avec un zoom sur les 20 variables les plus importantes du modèle |
| Alertes | Un tableau ✅ OK / 🚨 ALERTE par règle et par période |

**La référence** est le jeu de validation du projet précédent : 61 502 clients, sur lesquels le modèle a été évalué (AUC 0,785) et qu'il n'a pas vus pendant l'entraînement.

### Interpréter le monitoring

Commencez par le **tableau d'alertes**. Chaque règle a un seuil fixé à l'avance :

| Règle | Seuil | Ce que signifie une alerte |
|---|---|---|
| Taux d'erreur | > 5 % | Une application cliente envoie massivement des données invalides : regarder le tableau des erreurs par champ. |
| Erreurs internes (500) | > 0 | Le modèle ou le code a planté : consulter les logs de Render. |
| Latence p95 | > 1 s | L'API est trop lente pour un usage en quasi temps réel : vérifier la charge et le matériel. |
| Variables importantes en dérive | ≥ 50 % des 20 plus importantes | La clientèle ne ressemble plus à celle sur laquelle le modèle a été validé. |
| Dérive des scores | ≥ 0,1 | Le modèle ne produit plus les mêmes scores qu'à la validation. |
| Écart du taux de refus | > 10 points | L'activité de crédit change nettement : à expliquer au métier. |

**Comment lire la dérive.** Pour chaque variable, Evidently compare sa distribution en production à celle de la référence :
- pour une variable numérique, il calcule la distance de Wasserstein normalisée, c'est-à-dire le décalage exprimé en écarts-types de la référence ;
- pour une variable à 5 valeurs ou moins, il calcule la distance de Jensen-Shannon.

Une variable est en dérive à partir de 0,1.

**Une dérive des entrées n'est pas forcément un problème.** Il faut regarder si elle touche les variables importantes, et surtout si **les scores** changent. Comme on ne connaît le remboursement réel d'un client que des mois plus tard, la dérive des entrées et des scores sert d'alerte précoce.

### Résultats sur le trafic simulé

| | Période 1 (clients normaux) | Période 2 (campagne : clients jeunes, crédits +30 %) |
|---|---|---|
| Taux d'erreur | 2,1 % ✅ | 2,0 % ✅ |
| Latence p95 | 4,3 s 🚨 | 4,8 s 🚨 |
| Variables importantes en dérive | 35 % ✅ | 80 % 🚨 |
| Dérive des scores | 0,04 ✅ | 0,44 🚨 |
| Taux de refus (référence : 30,3 %) | 29,3 % ✅ | 47,2 % 🚨 |

- **Période 1** : il y a une dérive naturelle sur `PAYMENT_RATE` et sur les montants : les clients du jeu de test Kaggle ont des prêts plus courts (part du crédit remboursée chaque année : médiane 0,058 contre 0,050) et presque pas de crédits renouvelables. Elle n'a aucun effet sur les scores.
- **Période 2** : la campagne simulée est détectée à la fois sur les entrées, sur les scores et sur le taux de refus.
- **La latence** dépasse le seuil dans les deux périodes. La cause : 8 requêtes simultanées sur l'offre gratuite de Render, qui ne dispose que de 0,1 CPU. Le modèle représente 95 % du temps de réponse, et le débit plafonne à environ 1,7 appel par seconde. C'est l'objet de l'étape d'optimisation.

## Optimisation des performances

Le rapport complet est le notebook [notebooks/03_optimisation_performances.ipynb](notebooks/03_optimisation_performances.ipynb). Il contient les mesures, le profilage, les essais, la non-régression, le gain sur Render et la justification de la configuration.

**Le goulot d'étranglement n'était pas le modèle.**
- Le profilage (`cProfile`) montre que 80 % du temps de prédiction était passé dans l'imputation des valeurs manquantes. Ce code pandas du Projet 6 modifiait le tableau colonne par colonne, environ 150 fois par client.
- LightGBM ne représentait que 10 % du temps : ONNX Runtime n'aurait donc presque rien apporté.

**L'optimisation.** L'imputation est refaite en numpy dans `src/predict.py` (`imputer_rapide`) :
- avec les mêmes règles et les mêmes valeurs apprises ;
- avec le même `model.pkl` ;
- avec des scores identiques sur les 356 251 clients du Projet 6, vérifiés par un test dans la CI.

| | Avant | Après |
|---|---|---|
| Prédiction d'un client, en local | environ 12 ms | environ 2,7 ms |
| Latence serveur médiane sur Render (8 requêtes simultanées) | 2,8 s | 0,29 s |
| Latence serveur p95 sur Render | 4,4 s | 0,61 s ✅ (objectif : moins de 1 s) |
| Débit sur Render | 1,6 appel/s | 5,6 appels/s |

Les deux versions ont été comparées sur les mêmes clients, grâce à la colonne `version` de la base de production.

### Écriture en base en tâche de fond

Avant, l'API écrivait l'appel dans la base, puis seulement après envoyait la réponse : le client attendait l'écriture, qui ne le concerne pas. L'écriture est maintenant une **tâche de fond** (`BackgroundTask` de Starlette), lancée juste après l'envoi de la réponse.
- Un test vérifie l'ordre des événements : la réponse est entièrement envoyée, puis l'écriture a lieu. Ce test échoue avec l'ancien code.
- En local avec Docker Compose, la base est dans le conteneur voisin et l'écriture ne coûte que 0,7 ms : le temps vu par le client passe de 4,1 à 3,8 ms.
- En production, le gain est égal au temps d'écriture vers Neon, mesuré dans les logs de Render (`ecriture_bdd_ms`). Il protège aussi le client quand Neon est lent, par exemple lorsqu'il se réveille après une mise en veille.

### L'image Docker et le choix du matériel

Le script `scripts/mesure_docker.py` lance l'image en limitant ses ressources (`--cpus 0.1 --memory 512m`, comme l'offre gratuite de Render). Il mesure le démarrage, la latence, la mémoire et le nombre de fils.

| Médiane de 3 essais | Image d'origine | Image optimisée |
|---|---|---|
| Taille décompressée / à télécharger | 796 Mo / 172 Mo | **651 Mo / 144 Mo** |
| Fils de calcul du processus | 32 | **2** |
| Démarrage à 0,5 CPU | 2,5 s | **2,0 s** |
| Inférence, mémoire, débit sous charge | | identiques |
| Scores de 1 000 clients | | identiques (écart maximal : 0,0) |

**Le vrai levier, c'est le processeur.** On observe un effet de seuil :

| CPU alloué | 0,1 (Render gratuit) | 0,2 | 0,3 | 0,5 | 1 |
|---|---|---|---|---|---|
| Démarrage du conteneur | environ 1 min | 21 s | 7 s | **2 s** | 1 s |
| Inférence médiane | 187 ms | 10 ms | 3 ms | **2,5 ms** | 2,4 ms |

- Avec 0,1 CPU, Linux accorde au conteneur 10 ms de calcul toutes les 100 ms, puis le met en pause.
- Sur l'offre gratuite, l'API s'endort après 15 minutes sans requête : chaque réveil coûte donc environ une minute au premier client.
- **Recommandation pour une vraie mise en production : au moins 0,5 CPU, sans mise en veille.**

**Pistes non retenues** (détails dans le notebook) :
- un **build en plusieurs étapes** (« multi-stage ») : il ne ferait rien gagner, puisque les bibliothèques arrivent déjà compilées et qu'il n'y a aucun outil de compilation à retirer ;
- une **image Alpine** : les versions compilées de LightGBM ne fonctionnent pas dessus ;
- **retirer scikit-learn et pandas** : environ 80 Mo de moins, mais il faudrait réenregistrer le modèle dans un autre format.

Pour relancer les mesures :

```bash
python -m scripts.mesure_inference          # mesure locale et non-régression (sans base de données)
python scripts/simulation_trafic.py --normaux 1000 --derives 0 --taux-erreur 0 --bilan data/mesure_render.json   # trafic vers Render
docker build -t scoring-api:apres . && python scripts/mesure_docker.py --image scoring-api:apres --cpus 0.1 0.5 1 --repetitions 3   # image Docker
```

## Pipeline CI/CD

Le pipeline GitHub Actions ([.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)) se lance à chaque push et à chaque pull request sur `main`. Il enchaîne trois jobs, et chacun ne démarre que si le précédent a réussi :

| Job | Rôle | Push sur `main` | Pull request |
|---|---|---|---|
| `test` | Lance les tests pytest. Le job échoue si un test échoue ou si la couverture passe sous 90 %. | ✅ | ✅ |
| `build` | Construit l'image Docker, la lance, vérifie que `/health` et `/predict` répondent, puis la publie sur GitHub Container Registry. | ✅ (avec publication) | ✅ (sans publication) |
| `deploy` | Demande à Render de déployer la nouvelle image. | ✅ | ❌ |

- **Image Docker** : `ghcr.io/hadri2t/scoring-api`. Chaque version porte le hash du commit, et `latest` désigne la dernière.
- **Hébergement** : l'API tourne sur [Render](https://render.com), dans l'offre gratuite, à l'adresse https://scoring-api-latest-shx9.onrender.com. Render lance directement l'image publiée sur ghcr.io.
- **On déploie exactement l'image testée** : Render ne reconstruit pas l'API à partir du code. Le job `deploy` lui indique l'étiquette précise à lancer, c'est-à-dire le hash du commit.
- **Secrets** : le seul secret est l'URL de déploiement de Render (`RENDER_DEPLOY_HOOK`), rangée dans les secrets du dépôt GitHub. La publication sur ghcr.io utilise le jeton fourni automatiquement par GitHub (`GITHUB_TOKEN`).
- **Limites de l'offre gratuite** : l'API se met en veille après 15 minutes sans requête. La requête suivante la réveille, en environ une minute.
- **Pourquoi pas Hugging Face Spaces** : depuis juillet 2026, Hugging Face fait payer les Spaces Docker. Les Spaces Gradio restent gratuits, mais ils ne lancent pas d'image Docker : ils réinstallent le code Python eux-mêmes.

## Faire une prédiction sans l'API

```bash
python -m src.predict examples/client_exemple.json
# {'probabilite_defaut': 0.361, 'decision': 'accorde'}
```

- `probabilite_defaut` : probabilité que le client ne rembourse pas (entre 0 et 1).
- `decision` : `refuse` si la probabilité est supérieure ou égale à 0.50, sinon `accorde`.

Le client est décrit dans un fichier JSON au format `{nom_variable: valeur}`. Une variable peut valoir `null` si elle est inconnue.
