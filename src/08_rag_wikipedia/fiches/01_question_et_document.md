# Leçon 1 — Une question, un document et une réponse

## L'essentiel en 30 secondes

**Donner un document au GPT ne change pas ses poids.** On ajoute du texte à son entrée ; il continue cette entrée avec les poids déjà appris.

La source contient ici la réponse, mais notre mini-GPT ne la restitue pas dans l'essai consigné : il répète « Je ne sais pas ». La leçon montre le circuit et sa première limite, pas un RAG opérationnel.

[Script](../scripts/01_question_et_document.py) · [Parcours](../README.md) · [Sortie complète](../../../logs/08_rag_wikipedia/rag_01_question_et_document.txt)

Depuis la racine du dépôt :

```bash
.venv/bin/python src/08_rag_wikipedia/scripts/01_question_et_document.py
```

Il faut disposer localement de `models/checkpoints/livres_P4_theatre_meilleur.pt` et de `datasets/tokenized/bpe_4000.json`. Le script ne télécharge rien, n'entraîne rien et n'écrit aucun fichier. Le journal lié ci-dessus conserve l'exécution de référence ; relancer la leçon ne l'écrase pas.

## 1. Trois choses à ne pas confondre

On reprend « le chat dort . » et on ajoute un lieu :

| Élément | Exemple | Rôle |
|---|---|---|
| Document, ou source | `le chat dort dans la cuisine.` | Information disponible pour répondre |
| Question | `Où dort le chat ?` | Ce qu'on demande |
| Réponse attendue | `dans la cuisine.` | Notre repère pour juger le résultat |

La **réponse générée** est autre chose : c'est le texte réellement produit par le modèle. Elle peut être fausse, hors sujet, incomplète ou répétitive.

Le corrigé n'est pas ajouté à la fin de l'entrée. En revanche, « cuisine » est bien dans la source : c'est voulu. On n'évalue pas une mémorisation sans aide ; on regarde si le modèle sait utiliser un document.

## 2. Ce que reçoit vraiment le GPT

Le **prompt** est le texte d'entrée complet. Avec le document, il est exactement :

```text
Réponds brièvement à la question. Utilise la source si elle est fournie.
Si tu ne sais pas, indique-le.
Source : le chat dort dans la cuisine.
Question : Où dort le chat ?
Réponse :
```

Le modèle ne reçoit pas trois objets structurés « consigne », « source », « question » : il reçoit **une seule suite de tokens**. Les mots `Source` et `Question` sont des indications textuelles, pas des fonctions spéciales du programme.

Le tokenizer **BPE** découpe ce texte en morceaux, puis les remplace par des identifiants. Le GPT calcule le token suivant ; on l'ajoute et on recommence. Le script montre l'entrée exacte et ses identifiants pour ne pas masquer cette étape.

Sans document, seule la ligne `Source : ...` disparaît. La question, la consigne, le modèle et le choix du token le plus probable restent identiques.

## 3. Pourquoi compter avant de générer ?

La **fenêtre de contexte** est le nombre maximal de tokens que le modèle peut lire à la fois, ici `T_max = 256`. Un token n'est pas nécessairement un mot : un mot peut occuper plusieurs tokens.

Le générateur existant ne conserve que les 256 derniers tokens. À mesure qu'il écrit, une entrée trop longue perd donc son début, éventuellement le document lui-même.

On réserve la place de la réponse **avant** de générer :

```text
nombre de tokens du prompt + budget de réponse <= T_max
```

Mesures de l'exécution du 28 novembre 2026 :

| Entrée | Tokens du prompt | Réponse réservée | Total | Limite |
|---|---:|---:|---:|---:|
| Sans document | 56 | 24 | 80 | 256 |
| Avec document | 71 | 24 | 95 | 256 |

Le document ajoute **15 tokens**, en comptant son étiquette et son retour à la ligne. Il reste visible pendant toute la génération. Il n'y a ni token inconnu `<inc>` ni troncature dans ces entrées.

Le script refuse un dépassement, un budget nul ou négatif, un token inconnu ou un décodage qui ne restitue pas l'entrée. Il ne supprime pas silencieusement du texte pour continuer.

## 4. Quel modèle utilise-t-on ?

Le checkpoint **P4 + théâtre** provient de `06_corpus` : 17 836 800 paramètres, 8 blocs, 6 têtes, vecteurs de dimension 384, vocabulaire de 4 612 tokens et contexte de 256 tokens. La leçon utilise le CPU avec deux threads de calcul.

Un **checkpoint** contient les poids et la configuration nécessaires pour reconstruire le réseau. `eval()` le place en mode évaluation ; `requires_grad_(False)` et `inference_mode()` désactivent le calcul des gradients ici. Aucun optimiseur n'est utilisé.

La taille du vocabulaire et la forme des poids sont vérifiées au chargement. Attention : deux tokenizers pourraient avoir le même nombre de tokens, mais des identifiants différents. Le code d'entraînement associe ce modèle à `bpe_4000.json`, mais l'ancien checkpoint n'en conserve pas l'empreinte d'origine.

Les **empreintes SHA-256**, signatures du contenu des fichiers, figurent dans la sortie complète. Elles permettent d'identifier les fichiers de cet essai et de repérer un remplacement ultérieur, pas de prouver rétroactivement leur association historique.

## 5. Ce qui a réellement été produit

Génération **gloutonne** : à chaque étape, choisir le token le plus probable, sans tirage aléatoire. Les blocs ci-dessous ne montrent que les 24 nouveaux tokens, jamais le prompt recopié par l'affichage.

**Sans document :**

```text
 Je ne sais pas.
Réponse : Je ne sais pas.
Réponse : Je ne
```

**Avec document** (un retour à la ligne précède la première phrase) :

```text
Je ne sais pas.
Je ne sais pas.
Je ne sais pas.
Je ne sais pas.
```

Dans cet essai, ajouter le document ne donne pas la réponse attendue. L'échec ne vient pas d'une source absente de la fenêtre : elle tient bien dans les 256 tokens.

Il serait prématuré d'appeler cela une abstention fiable. La consigne invite à dire qu'on ne sait pas ; le modèle répète cette formule alors que la source permet de répondre. On n'a pas testé sa capacité à distinguer systématiquement les cas répondables des autres.

La coupure après 24 tokens est un choix de budget, pas une détection de fin de réponse. On n'augmente pas la longueur pour chercher après coup une phrase favorable.

## Ce qu'on en déduit

**Fournir une information et savoir l'utiliser sont deux capacités distinctes.** Le mini-GPT a appris à continuer des livres et du théâtre ; cette leçon ne démontre pas qu'il sait suivre une consigne d'extraction.

Les sorties diffèrent, mais cela ne suffit pas à établir une bonne utilisation du document. Avec une seule question, une consigne et un mode de génération, on ne peut conclure ni que le RAG échoue en général, ni qu'un modèle plus gros est nécessaire.

La suite reste utile : la leçon 02 préparera les passages Wikipédia, puis on évaluera la recherche indépendamment de la génération. La comparaison systématique viendra en leçon 06. Un éventuel affinage pour apprendre à exploiter les sources restera une décision distincte, pas une correction automatique de cet essai.
