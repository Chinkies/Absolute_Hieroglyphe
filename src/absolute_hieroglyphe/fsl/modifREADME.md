# Modification pour test

## StratifiedGroup vs nonStratified

datasets.py : 
- ligne 58-59 : version stratified
- ligne 61-63 : version nonStratified
Import ajouter pour la version nonStratified

## Archi tensorflow vs ancienne archi

fslTrainer.py :
- ligne 17-32 : ancienne archi
- ligne 34-55 : nouvelle archi (tensorflow)

## Shuffle False vs True

fslTrainer.py :
- ligne 104 : version shuffle False
- ligne 105 : version shuffle True

## CrossEntropyLoss passer poids inverse à la fréquence

fslTrainer.py :
- ligne 112 : ancienne version 
- ligne 113-115 : version fréquence inverse

A ajouté la fonction _compute_class_weights

https://colab.research.google.com/github/sicara/easy-few-shot-learning/blob/master/notebooks/my_first_few_shot_classifier.ipynb#scrollTo=fA79tlRVS5dB