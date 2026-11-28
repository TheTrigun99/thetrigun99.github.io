---
title: "Mind the dual gap, LASSO"
description: "Implémentation en NumPy des règles de Gap-Safe screening (Fercoq, Gramfort & Salmon) pour le LASSO en grande dimension (p ≫ n), divisant le temps de calcul par plus de 7 sur Leukemia."
categories: ML
tags: [ML]
toc: true
math: true
lang: fr
page_id: SOTA_lasso
permalink: /posts/SOTA_lasso/
---

## Introduction

Le solveur classique du LASSO par *coordinate descent* devient vite coûteux lorsque le nombre de variables est très grand devant le nombre d'observations ($p \gg n$).  
Les implémentations modernes accélèrent ce solveur à l'aide de *screening rules*, qui permettent d'éliminer de manière sûre des variables dont le coefficient optimal est nul.  
Dans ce billet, j'implémente et j'explique l'article [Mind the Duality Gap: Safer Rules for the Lasso](https://arxiv.org/pdf/1505.03410), qui exploite le *duality gap* pour construire des régions de sécurité convergentes et réduire fortement le coût du solveur.

Je me suis principalement appuyé sur *Convex Optimization* de Boyd et Vandenberghe pour acquérir les connaissances nécessaires à implémenter et comprendre cet article.

## Un peu de théorie

Avant de comprendre ce que fait l'article et pourquoi ça marche, on va d'abord changer de point de vue sur le LASSO.

Je rappelle que le problème primal du LASSO est :

$$
\hat{\beta}(\lambda)
=
\arg\min_{\beta}
\left(
  \frac{\| y - X\beta \|_2^2}{2}
+
\lambda\| \beta \|_1
\right)
$$
où $X \in \mathbb{R}^{n\times p}$ et $\beta \in \mathbb{R}^{p}$.

En décomposant entre résidus et features (on pose $\rho = y - X \beta$ pour le problème primal) et en utilisant le lagrangien :

$$
L(\rho,\theta, \beta)=\frac{\|\rho \|_2^2}{2} +\theta^{T}((y-X \beta)-\rho) + \lambda \| \beta \|_1
$$
où on a introduit $\theta$, la variable duale.  
On obtient ainsi le problème dual après avoir minimisé en $\rho$ et en $\beta$ :

$$
\hat{\theta}(\lambda)
=
\arg\max_{\theta' \in \Delta_X}
\frac{1}{2}\|y\|_2^2
-
\frac{\lambda^2}{2}
\left\|
\theta' - \frac{y}{\lambda}
\right\|_2^2
=\arg\max_{\theta' \in \Delta_X} g(\theta')
$$
où $\Delta_X = \{\theta' \in \mathbb{R}^n : |x_j^\top \theta'| \le 1,\ \forall j \in \{1,\ldots,p\}\}$ est le *dual feasible set* avec $\theta'=\frac{\theta}{\lambda}$ (la contrainte provient de la minimisation en $\beta$).  
On observe que le problème dual revient à :
$$
\hat{\theta}(\lambda)
=
\arg\min_{\theta' \in \Delta_X}
\left\|
\theta' - \frac{y}{\lambda}
\right\|_2
$$

et donc que $\hat{\theta}(\lambda)$ est la projection de $\frac{y}{\lambda}$ sur $\Delta_X$ pour la norme euclidienne. $\Delta_X$ étant convexe et fermé, celle-ci est unique par théorème.  
La solution du problème primal n'est, elle, pas forcément unique (en fonction du rang de $X$).

On note aussi qu'à l'optimum, $\lambda\hat{\theta}(\lambda)+X\hat{\beta}(\lambda)=y$, où l'on a pris en compte la normalisation par $\lambda$.

**Dans la suite on notera $\theta$ et plus $\theta'$ même s'il s'agit de la version normalisée.**  
En utilisant les conditions KKT sur $L(\rho,\theta, \beta)$, on trouve des conditions sur les $\beta_j$ (ce sont des calculs similaires à ceux qui ont été faits dans mon précédent post) :

$$
\hat{\beta}_{j}(\lambda)=0
\quad \text{dès que} \quad
|x_j^{\top}\hat{\theta}(\lambda)| < 1
$$

Le problème dual donne une solution unique et des conditions géométriques simples ; seul souci : on ne connaît pas la solution duale !

## Screening rules

Notre but ici est d'éliminer de manière sûre les variables inutiles. Une variable $\beta_j$ est inutile lorsque :
$$
|x_j^{T} \hat{\theta}(\lambda) |<1
$$

L'idée maintenant, c'est que comme on ne connaît pas la solution duale, on va regarder des ensembles $C$ un peu plus grands qui la **contiennent** (on appelle ces ensembles des *safe regions*) et demander une propriété plus forte.  
Si celle-ci est vérifiée, on saura qu'on peut rejeter la variable $\beta_j$ sans connaître la solution duale.

Cette propriété correspond à notre *safe rule* :
$$
\mu_C(x_j):= \sup_{\theta \in C} |x_j^{T}\theta| <1
$$

Comme la solution duale est dans l'ensemble $C$, on sait avec certitude que $\beta_j=0$.

On n'a pas encore défini l'ensemble $C$, mais on voit que si l'on peut calculer $\mu_C(x_j)$ explicitement et facilement, les calculs seront légers d'un point de vue computationnel.  
Pour cela, il faut bien choisir $C$ : un ensemble simple (pour limiter le coût de calcul de la *safe rule*) et le plus petit possible pour éliminer le plus grand nombre de variables inutiles.

L'article utilise une boule particulière, mais des dômes et d'autres figures géométriques ont aussi été étudiés dans la littérature.

Si l'on se base sur un seul ensemble $C$ que l'on utilise, disons, juste avant le solveur, on a une *règle statique*.  
L'article propose une *règle dynamique* qui agit à chaque étape du solveur (itératif, *coordinate descent*) et donne une suite d'ensembles qui converge (au sens où le diamètre tend vers 0) vers $\{ \hat{\theta}(\lambda) \}$.

## Mind the duality gap

### Les débuts

Pour une boule $B(c,r)$, on a $\mu_C(x_j)=|x_j^{T}c|+r\|x_j\|$.  
L'article utilise le *duality gap* pour trouver une suite de boules adéquates.  
En effet, pour tout couple primal/dual faisable, on a la dualité faible. Comme les conditions de Slater sont vérifiées ici, on dispose en plus de la dualité forte :
$$
\frac{1}{2}\|y\|^2
-
\frac{\lambda^2}{2}
\left\|\theta - \frac{y}{\lambda}\right\|^2
\le
\frac{1}{2}\|X\beta - y\|^2
+
\lambda \|\beta\|_1
$$
pour $\theta \in \Delta_X$ !  
On extrait donc une minoration de $\|\theta - \frac{y}{\lambda}\|$ pour tout $\theta \in \Delta_X$, et en particulier pour $\hat{\theta}(\lambda)$ :
$$
\left\lVert \theta - \frac{y}{\lambda} \right\rVert
\ge
\frac{\sqrt{\left(\lVert y \rVert^2 - \lVert X\beta - y \rVert^2 - 2\lambda \lVert \beta \rVert_1\right)_+}}{\lambda}
=\hat{R}_{\lambda}(\beta)
$$

On fixe maintenant un point $\theta \in \Delta_X$. Alors $\tilde{R}_{\lambda}(\theta)= \|\theta - \frac{y}{\lambda}\| \geq \|\hat{\theta}(\lambda) - \frac{y}{\lambda}\|$ par définition de la projection.  
Ainsi la solution duale se trouve dans une couronne (ou **annulus**) :
$$\hat{\theta}(\lambda) \in A\!\left(\frac{y}{\lambda},\tilde{R}_{\lambda}(\theta),\hat{R}_{\lambda}(\beta)\right)$$

### Intuition géométrique

Le *duality gap* nous apprend que la solution duale $\hat{\theta}(\lambda)$ est dans une couronne centrée en $\frac{y}{\lambda}$, mais cette information reste trop grossière : une couronne n'est pas une forme géométrique simple et pratique pour le *screening*.  
On va exploiter la structure convexe du problème pour en déduire une boule adaptée.

Rappelons que $\hat{\theta}(\lambda)$ est la projection de $\frac{y}{\lambda}$ sur $\Delta_X$, qui est **convexe et fermé**, donc le segment $[\theta,\hat{\theta}(\lambda)]$ reste dans l'ensemble. Or, comme $\hat{\theta}(\lambda)$ est le point de $\Delta_X$ le plus proche de $\frac{y}{\lambda}$, ce segment ne peut pas entrer dans la boule intérieure de la couronne (borne donnée par le *duality gap*).  
$\hat{\theta}(\lambda)$ est donc géométriquement contraint, et le point le plus éloigné de $\theta$ compatible avec ces contraintes est obtenu lorsque le segment partant de $\theta$ est tangent à la boule intérieure. Ce point est noté $\theta_{int}$ dans l'article et donne notre rayon de sécurité.  
On obtient ainsi une boule centrée en $\theta$ et contenant la solution duale.  
Pour conclure, la *safe region* est :
$$
C'=B\!\left(\theta,\left(\tilde{R}_{\lambda}(\theta)^2 - \hat{R}_{\lambda}(\beta)^2\right)^{1/2}\right)
$$
où le rayon correspond à $\|\theta_{int}-\theta\|$ (cf. figure 1 de l'article).

### Qui est $\theta$ ?

Un bref point sur le $\theta$ fixé plus haut.  
On a fait l'hypothèse que l'on dispose d'un $\theta \in \Delta_X$, mais il faut encore en choisir un.  
Avec les conditions KKT sur le problème dual, on sait que $\hat{\theta}(\lambda)$ est proportionnel au résidu : on construit donc à l'étape $k$ un vecteur $\theta_k$ à partir du résidu $\rho_k = y - X\beta_k$ et d'une constante $\alpha_k$ choisie de sorte que $\theta_k = \alpha_k \rho_k \in \Delta_X$.  
On choisit $\alpha_k$ comme la meilleure mise à l'échelle du résidu $\rho_k$ qui reste dualement faisable — autrement dit, la projection du coefficient optimal non contraint sur l'intervalle de faisabilité imposé par $\Delta_X$.

### Construction de la safe region

On note $r'(\theta,\beta)$ le rayon de la boule choisie.  
On a $r'(\theta,\beta)^2 \leq r(\theta,\beta)^2 := \frac{2}{\lambda^2}G(\theta,\beta)$ où $G(\theta,\beta)$ correspond au *duality gap*, et $r(\hat{\theta}(\lambda),\hat{\beta}(\lambda))=0$ par dualité forte.

On utilise le *duality gap* comme rayon plutôt que le rayon géométrique précédent, parce que le *duality gap* est un critère d'arrêt standard dans les solveurs et est donc déjà calculé. En effet, si $G(\theta,\beta) \leq \epsilon$, alors par dualité forte $P_{\lambda}(\beta)-P_{\lambda}(\hat{\beta}(\lambda)) \leq \epsilon$.  
C'est donc numériquement avantageux.

On pose $C=B(\theta,r(\theta,\beta))$.  
Comme le rayon est construit à partir de $G(\theta,\beta)$, si le solveur converge vers $(\hat{\theta}(\lambda),\hat{\beta}(\lambda))$, alors le rayon tend vers 0.  
Ainsi $C_{k}=B(\theta_k,r(\theta_k,\beta_k))$ est une *safe region* qui converge vers $\{\hat{\theta}(\lambda)\}$ quand $\lim(\theta_k,\beta_k)=(\hat{\theta}(\lambda),\hat{\beta}(\lambda))$.

## Implémentation

L'article donne un pseudo-code qu'il faut néanmoins bien adapter (vectorisation et suppression des calculs redondants), car sur de gros datasets comme Leukemia les redondances coûtent très cher.

Vous trouverez le code exact dans mon [repo GitHub](https://github.com/TheTrigun99/mlfromscratch/tree/main/lasso) !

Je rappelle que l'algorithme s'exécute *pendant* le solveur, sans changer le solveur lui-même : le *coordinate descent* reste identique, on ajoute uniquement un *screening* qui élimine les variables passives afin de ne mettre à jour que les variables actives.

Voici le pseudo-code donné dans l'article :
![Pseudo-code du screening Gap-Safe](/assets/img/lasso/image.png)

Je n'ai pas évoqué le *warm-start* plus haut, mais cela consiste à initialiser $\beta_{k+1}$ à partir de $\beta_k$ plutôt que de 0 (c'est très efficace en pratique car pour deux valeurs proches de $\lambda$, les solutions successives du LASSO sont généralement proches le long du chemin de régularisation).

J'omets ici la fonction `__init__`, qui est la même que dans mon post précédent au détail près que j'y ai placé la cible `y` et sa version centrée `yc`.

Le paramètre `f` du pseudo-code correspond à la fréquence à laquelle on effectue le *screening*. Celui-ci ayant un coût, il est inutile de l'exécuter à chaque *epoch*.

Comme suggéré par le pseudo-code, on commence par calculer l'ensemble actif/passif et $\theta$ :

{% highlight python %}

    def gap(self,beta,theta,a,rho):
        Gap = max((
            0.5 * np.sum((rho)**2)
            + a * np.sum(np.abs(beta))
            - 0.5 * np.sum(self.yc**2)
            + 0.5 * (a**2) * np.sum((theta - self.yc / a)**2)), 0.0)
        return Gap

    def safe_active_set(self,theta,beta,a,rho):
        gap = self.gap(beta,theta,a,rho)
        r = np.sqrt(2 * gap)/a
        scores = np.abs(self.Xc.T @ theta) + r * np.sqrt(self.Xn2)

        active = np.where(scores >= 1)[0]
        z_passiv = np.where(scores < 1)[0]
        return active,z_passiv
  
    def compute_theta(self,rho,active,a):
        
        if len(active)==0:
            return np.zeros_like(rho)
        
        m = np.max( np.abs( self.Xc[:, active ].T @ rho ))
        
        if m == 0:
            return np.zeros_like(rho)
        
        alpha0 = np.dot(self.yc, rho) / ( a * np.dot(rho, rho))
        alpha = min( max(-1/m, alpha0), 1/m )
        return alpha * rho
{% endhighlight %}

`gap` calcule le *duality gap* — notez que l'on passe le résidu $\rho$ en argument !  
`safe_active_set` calcule notre *safe region* $C$ à l'aide de `gap` ci-dessus.

{% highlight python %}
        scores = np.abs(self.Xc.T @ theta) + r * np.sqrt(self.Xn2)
        active = np.where(scores >= 1)[0]
        z_passiv = np.where(scores < 1)[0]
{% endhighlight %}

Ici, j'ai vectorisé les calculs de la *safe rule* avec NumPy, ce qui change vraiment la donne pour le temps d'exécution sur un gros dataset comme Leukemia où $p=7000$.

On récupère ensuite `active` et `z_passiv`, qui permettent d'écarter les variables passives et de n'exécuter le CD (*coordinate descent*) que sur l'ensemble actif.  
On calcule ensuite $\theta$ via $\alpha$ (avec $\rho$ en argument).  
On met à jour le résidu en direct dans la boucle de CD, d'où le fait de le passer en argument à chaque fonction ci-dessus. En effet, recalculer $\rho$ de zéro est très coûteux lorsque $p$ est grand (même avec *screening*), car cela demande $O(n \cdot p)$ opérations, alors que la mise à jour incrémentale se fait en $O(n)$.

{% highlight python %}
    def safe_gap_rule(self,tol,iter,bi,f,a):
        active = np.arange(self.p)
        beta = bi.copy()
        rho = self.yc - self.Xc @ beta
        theta = self.compute_theta(rho,active,a)
        for i in range(iter):
            
            if i % f == 0:

                active ,passiv = self.safe_active_set(theta,beta,a,rho)
                
                if len(passiv) > 0:
                    rho = rho + self.Xc[:, passiv] @ beta[passiv]
                    beta[passiv] = 0.0
                theta = self.compute_theta(rho,active,a)
                if len(active) == 0:
                    break
            if self.gap(beta,theta,a,rho)<tol:
                break
            for j in active:
                x_j = self.Xc[:, j]
                r_j = rho + x_j * beta[j]
                beta_new_j = self.s_threshold(np.dot(x_j, r_j), a) / self.Xn2[j]
                delta = beta_new_j - beta[j]
                rho = rho - x_j * delta
                beta[j] = beta_new_j
        return beta
{% endhighlight %}

Voici la fonction principale `safe_gap_rule`, qui gère à la fois le *screening* et le CD.  
On commence par définir les paramètres initiaux ($\rho$, $\theta$ et `active`, l'ensemble des indices des variables actives).  
Comme dit plus haut, on ne fait pas le *screening* à chaque *epoch*, mais uniquement lorsque `i % f == 0`.

{% highlight python %}
                if len(passiv) > 0:
                    rho = rho + self.Xc[:, passiv] @ beta[passiv]
                    beta[passiv] = 0
                theta = self.compute_theta(rho,active,a)
                if len(active) == 0:
                    break
{% endhighlight %}

Ensuite, on met à jour le résidu incrémentalement durant l'algorithme au lieu de le recalculer entièrement, ce qui évite la complexité en $O(n \cdot p)$.

{% highlight python %}
rho = rho + self.Xc[:, passiv] @ beta[passiv]
{% endhighlight %}

On retire ainsi du résidu la contribution des coefficients mis à zéro.  
Cette étape ne s'applique que s'il y a des variables passives (`len(passiv) > 0`).

{% highlight python %}
      rho = rho - x_j * (beta_new_j - beta[j])
{% endhighlight %}

Lorsque l'on met à jour les variables actives, on soustrait la variation de la coordonnée $\beta_j$.  
On évite donc bien de recalculer $y - X\beta$ entièrement.  
On note que si `len(active) == 0`, on s'arrête immédiatement, car on sait alors que $\beta = 0$.  
Le reste correspond quasiment au CD classique implémenté dans mon précédent post.  
Ici, j'utilise le *duality gap* comme critère d'arrêt : c'est plus rigoureux que le critère naïf basé sur la variation des coefficients, et il est déjà calculé dans l'algorithme pour construire la *safe region*.

## Résultats

Sur Leukemia, l'implémentation avec *screening* dynamique réduit fortement le temps de calcul par rapport à une *coordinate descent* naïve en pur Python/NumPy (on passe de plus de 10 minutes à 80 secondes).  
Elle reste cependant nettement plus lente que scikit-learn, qui bénéficie d'une implémentation bas niveau très optimisée.  
Le but ici n'est donc pas de rivaliser avec scikit-learn en temps brut, mais de reproduire correctement l'idée de l'article et de montrer son impact concret sur le solveur.  
Voici ci-dessous le chemin de régularisation LASSO produit par notre code, qui coïncide avec celui obtenu avec scikit-learn :

![Chemin de régularisation LASSO avec Gap-Safe screening](/assets/img/lasso/saferule.webp)

## Ressources

- [Convex Optimization, Boyd and Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/)
- O. Fercoq, A. Gramfort, J. Salmon.  
   *Mind the Duality Gap: Safer Rules for the Lasso*.  
   ICML 2015.  
   [arxiv.org/abs/1505.03410](https://arxiv.org/abs/1505.03410)
