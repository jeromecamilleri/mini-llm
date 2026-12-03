# `chercher_fichiers.py` : corrections et tests DIFFÉRÉS (revue du 2026-12-01, rien n'est appliqué)

Statut : proposé, non autorisé à appliquer. La capacité n'est pas validée. Tant que ces points ne sont pas traités,
la démonstration d'acquisition est `--simule` seulement et n'admet jamais cette capacité dans un registre réel.

## Corrections proposées
- **A. Quota de contenu** : compteur au niveau du module, indexé par l'identité (`st_dev`, `st_ino`) de la racine ;
  remis à zéro au redémarrage du processus (limite à documenter ; quota persistant = couche de mémoire).
  Reproduit : une nouvelle instance repart de 0 après 20 recherches.
- **B. Racine épinglée** : `realpath`, `open(O_DIRECTORY|O_NOFOLLOW)`, comparaison `fstat`/`stat`, refus de `/` par identité ;
  descripteur conservé dans un objet de classe dédiée (PAS un `int`/`dict` de la fermeture : `empreinte_fonction` hache
  ces types, l'empreinte varierait à chaque exécution) ; parcours sur `os.dup` ; `fermer()` en attribut de la fonction.
  Reproduit : dossier racine renommé puis remplacé, l'outil lit le nouveau.
- **C. Délai** : limite à documenter (contrôle entre deux entrées, pas d'interruption d'un appel noyau bloquant sur
  système de fichiers réseau, FUSE ou disque défaillant). Précondition humaine : racine locale. Pas de thread ni de
  `SIGALRM`. Sous-processus tué à l'échéance seulement si le mode `contenu` est admis un jour.
- **D. `lire_argument`** : refuser un texte non `str` ou de plus de 300 caractères ; convertir en `int` seulement
  1 à 4 chiffres ASCII, sinon laisser la chaîne. Reproduit : 5000 chiffres lèvent `ValueError`, un entier lève `AttributeError`.
- **Mode `nom` seul** : `creer_chercher_fichiers(racines, modes=("nom",))`, `modes` aussi passé à `lire_argument` dans
  `fonction_065` (pour entrer dans l'empreinte), `PARAMETRES_NOM` et `CHERCHER_FICHIERS_NOM` dans `catalogue.py`,
  `CHERCHER_FICHIERS` (nom + contenu) reste en `CANDIDATES`. Aucune modification de `capacites.py`.

## Tests à écrire plus tard
- A : quota partagé entre deux instances de même racine ; indépendant entre racines ; non consommé par un mode refusé.
- B : échange du dossier racine (l'ancien contenu reste lu) ; racine `/` ou lien vers `/` refusée ; pas de fuite de
  descripteur après `fermer()` ; empreinte stable entre deux instances de même racine.
- C : arrêt par délai (horloge simulée), par `FICHIERS_MAX`, troncature à 2000 entrées, `SORTIE_MAX`.
  L'appel noyau bloquant n'est pas testable : documenté.
- D : 5000 chiffres, chiffres non ASCII, `None`, entier, texte trop long, `max=0`, `max=-1`.
- Mode `nom` : `contenu x` refusé par `chercher` et par `fonction_065` sans consommer de quota ; empreinte différente entre
  `modes=("nom",)` et les deux modes.
- Non couverts aujourd'hui : fichier de plus de 1 Mo, FIFO, sous-dossier illisible.

## Risques résiduels à conserver dans la documentation de la capacité
Les noms de fichiers sont déjà une information sensible ; les exclusions par noms sont un filet, pas une garantie de
confidentialité ; liens physiques non détectés ; quota remis à zéro au redémarrage ; appel noyau bloquant ; la racine
épinglée suit le dossier d'origine même déplacé ; l'empreinte ne couvre ni les modules importés ni les objets complexes.
