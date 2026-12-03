"""
09_agents — leçon 02 : l'outil « calculer »
============================================

Arithmétique évaluée en parcourant l'arbre syntaxique de l'expression (jamais `eval`) : seuls
+ - * / ** et le moins unaire sont permis. Comportement identique à la leçon 01 ; les limites de
complexité arrivent en leçon 03.
"""

import ast
import operator

OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def calculer(expression):
    """Évalue une expression arithmétique sans jamais exécuter de code."""
    def evaluer(noeud):
        if isinstance(noeud, ast.Constant) and isinstance(noeud.value, (int, float)):
            return noeud.value
        if isinstance(noeud, ast.BinOp) and type(noeud.op) in OPERATIONS:
            return OPERATIONS[type(noeud.op)](evaluer(noeud.left), evaluer(noeud.right))
        if isinstance(noeud, ast.UnaryOp) and type(noeud.op) in OPERATIONS:
            return OPERATIONS[type(noeud.op)](evaluer(noeud.operand))
        raise ValueError("seules les opérations + - * / ** sont permises")
    nettoyee = expression.replace(" ", "").replace(",", ".")
    return str(evaluer(ast.parse(nettoyee, mode="eval").body))
