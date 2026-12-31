import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from pathlib import Path

#extra imports voor de classifiers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score)

#Effect van grootte en kleur van de afbeelding

def load_image(image_path, target_size, convert_to_grayscale):
    img = Image.open(Path('archive')/image_path) #path naar de map 'archive' waar de afbeeldingen zich bevinden en gebruik gemaakt van pathlib om de juiste pad te maken
    if target_size:
        img = img.resize(target_size)  # original size = (224, 224)
    if convert_to_grayscale:
        img = img.convert('L')  # original color = RGB
    return img


def split_train_test_valid(df): #splitsen in train, test en validatie sets
    df_train = df.loc[df['data set'] == 'train']
    df_test = df.loc[df['data set'] == 'test']
    df_validation = df.loc[df['data set'] == 'valid']
    return df_train, df_test, df_validation


def extract_labels(df, labels):
    return df.loc[df['labels'].isin(labels)]


def transform_X_y(df, target_size, convert_to_grayscale):
    result = df.apply(lambda row: np.array(load_image(row.loc['filepaths'], target_size, convert_to_grayscale)), axis=1)
    numpy_result = np.stack(np.array(result))
    return numpy_result.reshape(numpy_result.shape[0], np.prod(numpy_result.shape[1:])), np.array(df['labels'])

def preprocessing(df, labels, target_size=(112,112), convert_to_grayscale=True, show_info=False):
    df = extract_labels(df, labels)
    df['labels'] = df['labels'].cat.remove_unused_categories() #verwijder ongebruikte categorieën nl. de 95 andere sporten
    df_train, df_test, df_validation = split_train_test_valid(df)
    X_train = transform_X_y(df_train, target_size, convert_to_grayscale)[0]
    y_train = transform_X_y(df_train, target_size, convert_to_grayscale)[1]
    X_test = transform_X_y(df_test, target_size, convert_to_grayscale)[0]
    y_test = transform_X_y(df_test, target_size, convert_to_grayscale)[1]
    X_validation = transform_X_y(df_validation, target_size, convert_to_grayscale)[0]
    y_validation = transform_X_y(df_validation, target_size, convert_to_grayscale)[1]
    return (X_train, y_train), (X_test, y_test), (X_validation, y_validation)

def binary_clf_precision_recall(classifier, binary_label, X_train, y_train, X_test, y_test):
    #SGD binair: precision en recall
    y_train_binary = (y_train == binary_label)
    y_test_binary = (y_test == binary_label)
    #classifier trainen
    classifier.fit(X_train, y_train_binary)
    #voorspellingen doen
    y_pred = classifier.predict(X_test)
    precision = precision_score(y_test_binary, y_pred)
    recall = recall_score(y_test_binary, y_pred)
    f1 = f1_score(y_test_binary, y_pred)
    return precision, recall, f1

def clf_cross_validation(classifier, X_train, y_train, X_test, y_test):
    #SGD: gemiddelde van 3-fold cross-validatie
    #opmerking: training set = oorspronkelijk train set + test set
    X = np.concatenate((X_train, X_test))
    y = np.concatenate((y_train, y_test))
    score = cross_val_score(classifier, X, y, cv=3, scoring='accuracy')
    return score

def clf_confusion_matrix(classifier, X_train, y_train, X_test, y_test):   
    #SVC: confusion matrix
    classifier.fit(X_train, y_train)
    #voorspellingen doen
    y_pred = classifier.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(f'Confusion matrix:\n{cm}')
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.show()

def classification(X_train, y_train, X_test, y_test):
    #SGD binair: precision en recall
    precision, recall, f1 = binary_clf_precision_recall(SGDClassifier(random_state=42),'football', X_train, y_train, X_test, y_test)
    precision_dummy, recall_dummy, f1_dummy = binary_clf_precision_recall(DummyClassifier(), 'football', X_train, y_train, X_test, y_test)
    print(f'''
    Stochastic gradient descent:
    \tprecision: {precision}
    \trecall: {recall}
    \tf1 score: {f1}
    Dummy:
    \tprecision: {precision_dummy}
    \trecall: {recall_dummy}
    \tf1 score: {f1_dummy}
    ''')
    #SGD: gemiddelde van 3-fold cross-validatie
    score = clf_cross_validation(SGDClassifier(random_state=42), X_train, y_train, X_test, y_test)
    score_dummy = clf_cross_validation(DummyClassifier(), X_train, y_train, X_test, y_test)
    print(f'''
    Stochastic gradient descent:
    \tscore: {score}
    Dummy:
    \tscore: {score_dummy}
    ''')
    #SVC: confusion matrix
    plt.rc('font', size=9)
    clf_confusion_matrix(SVC(random_state=42), X_train, y_train, X_test, y_test)
    plt.show()
    clf_confusion_matrix(DummyClassifier(), X_train, y_train, X_test, y_test)
    plt.show()


def main():
    #Je start met het importeren van je dataset: Je gebruikt hiervoor een Pandas dataframe. 
    df = pd.read_csv('sports.csv')
    #Twee van de vier kolommen zijn categorisch. Zorg ervoor dat je dataframe dit ook reflecteert. 
    df['labels'] = df['labels'].astype('category')
    df['data set'] = df['data set'].astype('category')
    #Verwijder (indien nodig) observaties waarvoor er ontbrekende/ongeldige waarden zijn. 
    #dubbele rijen verwijderen
    print(df.duplicated().sum()) # aantal dubbels = 0
    df = df.drop_duplicates() #in principe niet nodig want er zijn geen dubbele rijen
    #ontbrekende waarden verwijderen
    print((df.isna()).sum()) # aantal ontbrekende waarden = 0 in iedere kolom
    df = df.dropna() #in principe niet nodig want er zijn geen ontbrekende waarden
    #Kies zelf vijf sporten uit en verwijder de observaties voor alle andere sporten uit je dataframe. Let op: verwijder ze enkel uit je dataframe (i.e. de gegevens in het intern geheugen) en niet uit je volledige dataset (i.e. de folder op je harde schijf).
    selected_labels = ['formula 1 racing', 'cheerleading', 'football', 'lacrosse', 'baseball']
    (X_train, y_train), (X_test, y_test), (X_validation, y_validation) = preprocessing(df, selected_labels, show_info=True)
    classification(X_train, y_train, X_test, y_test)


if __name__ == '__main__':
    main()

#Testing van enkele settings van de parameters target_size en convert_to_grayscale
# Vergelijking afbeeldingsgrootte en kleur (True = grijswaarden, False = RGB):
# Bij de standaard (56x56, True) behaalt 0.6 en SGD precision 0.2 en f1: 0.2
# Bij (56x56, False) verandert de accuracy naar 0.6 en SGD precision 0.4 en f1: 0.4
# Bij (28x28, True) verandert de accuracy naar 0.6 en SGD precision 0.33 en f1: 0.25
# Bij (28x28, False) verandert de accuracy naar 0.6 en SGD precision 0.33 en f1: 0.36363636
# Bij (112x112, True) verandert de accuracy naar 0.6 en SGD precision 0.5  en f1: 0.28571428
# Bij (112x112, False) verandert de accuracy naar 0.6 en SGD precision 0.25 en f1: 0.222222
# Bij (224x224, True) verandert de accuracy naar 0.6 en SGD precision 0.33 en f1: 0.25
# Bij het orgineel (224x224, False) verandert de accuracy naar 0.6 en SGD precision 0.25 en f1: 0.222222

# Besluit: 
# De afbeeldingsgrootte en kleurconversie hebben geen aantoonbare invloed op de accuracy van de SVC-classifier, aangezien deze bij alle instellingen 60% blijft.
# Bij de SGD-classifier zijn er wel verschillen in precision en F1-score. 
# De hoogste precision (0,50) wordt behaald bij 112 × 112 pixels met grijswaarden, terwijl de hoogste F1-score (0,40) wordt behaald bij 56 × 56 pixels in RGB.
# Dit toont aan dat een grotere afbeelding of het gebruik van grijswaarden niet noodzakelijk tot betere classificatieresultaten leidt.
# Wanneer precision en recall even belangrijk zijn, levert 56 × 56 pixels in RGB de beste balans op.
# Bovendien vragen grotere afbeeldingen meer rekencapaciteit en verwerkingstijd.


