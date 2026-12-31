# AI in de sport

Projecten en voorbeeldcode voor het vak **AI in de sport**, bachelor in de Sporttechnologie, academiejaar 2026-2027.

**Auteur van de projecten:** Yelena Hostens

De repository bestaat uit twee delen:

| Map | Inhoud | Gemaakt door |
|---|---|---|
| `MijnProjecten` | Opdracht 1, 2 en 3 | Mezelf, op basis van de opgaven van de docent |
| `SampleCode` | Lesmateriaal van hoofdstuk 4 tot en met 11 en een voorbeeld van een random forest | De docent; sommige oefeningen zijn ingevuld |

## Structuur

```
MijnProjecten/
├── Opdracht 1/
│   ├── opgave 1/
│   │   ├── opdracht1_opgave1_Hostens_Yelena.py
│   │   └── sports.csv
│   └── opgave 2/
│       ├── opdracht1_opgave2_Hostens_Yelena.py
│       ├── athlete_events.csv
│       ├── noc_regions.csv
│       └── *.png                  (figuren van de clustering)
├── Opdracht 2/
│   ├── opdracht2_HostensYelena.py
│   ├── fietsvermogen.csv
│   └── Opdracht 2.pdf             (opgave)
└── Opdracht 3/
    ├── Opdracht3_computervisie_HostensYelena.py
    ├── pong.mp4
    ├── frames_bal/                (frames uit de video, gemaakt door het script)
    └── Opdracht 3 - computervisie.pdf

SampleCode/
├── H4 dataverwerking/
├── H5 expertsysteem/
├── H6 supervised learning/
├── H7 unsupervised learning/
├── H8 neurale netwerken/
├── H9 deep learning/
├── H10 computervisie/
├── H11 segmentatie en pose estimation/
└── example_code_randomforest.py
```

## Mijn projecten

| Project | Onderwerp | Technieken |
|---|---|---|
| Opdracht 1, opgave 1 | Sporten herkennen op afbeeldingen | SGD, SVC, cross-validatie |
| Opdracht 1, opgave 2 | Olympische atleten clusteren | K-means, DBSCAN, Gaussian mixture |
| Opdracht 2 | Fietsvermogen voorspellen | Multilayer perceptron (scikit-learn en Keras) |
| Opdracht 3 | Score bijhouden in een Pong-video | OpenCV, blobdetectie |

### Opdracht 1, opgave 1: sporten herkennen op afbeeldingen

Het script classificeert afbeeldingen van vijf sporten: formule 1, cheerleading, football, lacrosse en baseball.

- **Binaire classificatie:** football tegenover de andere sporten met `SGDClassifier`, beoordeeld met precision, recall en F1-score.
- **Cross-validatie:** drievoudige cross-validatie op de vijf sporten.
- **Confusion matrix:** classificatie van de vijf sporten met `SVC`.
- **Vergelijking:** elk model wordt naast een `DummyClassifier` gelegd.

Ik testte ook het effect van de grootte en de kleur van de afbeeldingen:

| Grootte | Kleur | Accuracy SVC | Precision SGD | F1 SGD |
|---|---|---|---|---|
| 28 x 28 | grijs | 0,60 | 0,33 | 0,25 |
| 28 x 28 | RGB | 0,60 | 0,33 | 0,36 |
| 56 x 56 | grijs | 0,60 | 0,20 | 0,20 |
| 56 x 56 | RGB | 0,60 | 0,40 | **0,40** |
| 112 x 112 | grijs | 0,60 | **0,50** | 0,29 |
| 112 x 112 | RGB | 0,60 | 0,25 | 0,22 |
| 224 x 224 | grijs | 0,60 | 0,33 | 0,25 |
| 224 x 224 | RGB | 0,60 | 0,25 | 0,22 |

**Besluit:** grotere afbeeldingen of grijswaarden geven niet noodzakelijk een beter resultaat. De testset telt maar 25 afbeeldingen (5 per sport), dus kleine verschillen zeggen weinig.

> **Let op:** de afbeeldingen zelf staan niet in deze repository. Download ze via [Kaggle](https://www.kaggle.com/datasets/gpiosenka/sports-classification) en plaats de mappen `train`, `test` en `valid` in een map `archive` naast het script.

### Opdracht 1, opgave 2: olympische atleten clusteren

Het script groepeert atleten op basis van hun genormaliseerde lengte en gewicht. Het vergelijkt twee groepen sporten:

- **Groep 1:** gewichtheffen, worstelen, boksen en touwtrekken
- **Groep 2:** basketbal, tennis, volleybal en beachvolleybal

Na het verwijderen van rijen zonder lengte of gewicht blijven 22 192 rijen over.

| Algoritme | Instellingen | Resultaat |
|---|---|---|
| K-means | `n_clusters=2` | 2 clusters, vooral een splitsing tussen kleinere/lichtere en grotere/zwaardere atleten |
| DBSCAN | `eps=0.2`, `min_samples=20` | 1 grote en 1 heel kleine cluster, 285 ruispunten |
| Gaussian mixture | `n_components=2` | 2 clusters, geconvergeerd na 22 iteraties |

De figuren staan als `.png` in de map. `sportgroepen.png` toont de echte sportgroepen, zodat je de clusters ermee kunt vergelijken.

### Opdracht 2: fietsvermogen voorspellen

Twee neurale netwerken voorspellen het vermogen (W) van een wielrenner op basis van de snelheid (km/h) en de helling (%). De dataset bevat 2000 gesimuleerde segmenten van één minuut.

Het script:

1. verwijdert dubbele rijen, ontbrekende waarden en onrealistische metingen;
2. splitst de data in 90 % training en 10 % test en schaalt de inputs;
3. traint een netwerk met scikit-learn en een met Keras;
4. toont de voorspellingen in een 3D-figuur en bewaart die in `figs/`.

| Model | Verborgen lagen | RMSE | Procentuele fout |
|---|---|---|---|
| scikit-learn `MLPRegressor` | 64, 16, 16 | 13,10 W | 5,8 % |
| Keras `Sequential` | 64, 64 | 12,61 W | 5,6 % |

Beide modellen halen het doel van de opgave: een fout kleiner dan 6 %. De cijfers kunnen licht verschillen per computer en per versie van de bibliotheken.

De functies `test_meerdere_mlp` en `test_meerdere_keras` zoeken de beste instellingen. Ze staan in `main()` in commentaar omdat ze veel netwerken na elkaar trainen.

### Opdracht 3: scoresysteem voor Pong

Het script volgt de bal in een video van het spel Pong en berekent daaruit de eindscore.

1. De video wordt opgesplitst in 936 frames.
2. Elk frame wordt omgezet naar grijswaarden en daarna naar zwart-wit. Een closing vult kleine onderbrekingen op.
3. Een blobdetector zoekt de bal op basis van kleur, grootte en vorm.
4. Is de bal drie frames na elkaar niet te vinden, dan kijkt het script naar de laatste positie. Verdween de bal links, dan scoort de rechterspeler, en omgekeerd. Verdween de bal in het midden of aan de boven- of onderrand, dan telt dat als een detectiefout.

**Eindscore: linkerspeler 1, rechterspeler 3**

| Punt | Speler | Frame |
|---|---|---|
| 1 | Links | 158 |
| 2 | Rechts | 244 |
| 3 | Rechts | 775 |
| 4 | Rechts | 856 |

De drempels en grenzen zijn afgestemd op deze video. Voor een andere video moeten ze aangepast worden.

## Installatie en gebruik

Gebruik Python 3.10 tot en met 3.13. TensorFlow, nodig voor opdracht 2, werkt nog niet met nieuwere versies.

```
pip install numpy pandas matplotlib pillow scikit-learn tensorflow opencv-python
```

Voer elk script uit vanuit zijn eigen map, anders vindt het de data niet. Bijvoorbeeld:

```
cd "MijnProjecten/Opdracht 2"
python opdracht2_HostensYelena.py
```

Figuren openen in een apart venster. Sluit het venster om het script verder te laten lopen.

## SampleCode

Dit lesmateriaal komt van de docent en is niet mijn eigen werk. Elk hoofdstuk heeft een eigen `README.md` met uitleg en een `requirements.txt` met de nodige bibliotheken.

| Hoofdstuk | Onderwerp |
|---|---|
| H4 dataverwerking | Data beschrijven, opschonen, transformeren en visualiseren |
| H5 expertsysteem | Regels, kennisbank, forward en backward chaining |
| H6 supervised learning | Classificatie, lineaire en polynomiale regressie |
| H7 unsupervised learning | K-means, DBSCAN en Gaussian mixtures |
| H8 neurale netwerken | Perceptron en multilayer perceptron |
| H9 deep learning | Neurale netwerken met Keras, early stopping en dropout, beelden herkennen; oefening op tennisslagen |
| H10 computervisie | Pixels, kleuren en maskers, een bal volgen in video met OpenCV; oefening op een vrije worp |
| H11 segmentatie en pose estimation | Lokaliseren en segmenteren met YOLO, gewrichtshoeken uit poses, een model verder trainen; oefening op padelforehands |

`example_code_randomforest.py` is een kort voorbeeld van een `RandomForestClassifier` met confusion matrix, precision en recall. Het is een sjabloon: vul eerst zelf `X` (data) en `y` (labels) in.

## Bronnen

- **Afbeeldingen van sporten en `sports.csv`:** [100 Sports Image Classification](https://www.kaggle.com/datasets/gpiosenka/sports-classification), Gerald Piosenka, Kaggle
- **`athlete_events.csv` en `noc_regions.csv`:** [120 years of Olympic history](https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results), Kaggle
- **`fietsvermogen.csv`, `pong.mp4`, de opgaven en de functie `plot_regression_3d`:** aangeleverd door de docent
