import numpy as np
from math import log,sqrt,exp
import random as rd

def Make_table_verite(n):
    """creation de la table de verité mais pour les -X_j j in J"""
    form='0'+str(n)+'b'
    table_verite=[list(format(x,form)) for x in range(2**(n-1))]
    # conversion de chaque elements en int
    table_verite=np.array([[-1 if x=='0' else int(x)  for x in value] for value in table_verite]) 
    table_verite=np.concatenate((table_verite,table_verite[::-1]*(-1)),axis=0)
    return(table_verite)

def Make_jeu_donnee(L,n):
    """Liste est une liste de la forme : [[mu1 Cov1],[mu2 cov2],...]
    et n est le nombre de point de chaque cluster que l'on veut simuler
    Return un tableau n*len(L) avec pour chaque ligne, les coordonnées du point
    et son appartenance au cluster (cas à 2 cluster :+1 ou -1)
    /!\ Fonctionne que pour 2 cluster (Pb pour creation de b)"""
    Liste_point=[]
    x=[]
    y=[]
    for i in range(len(L)):
        Liste_point.append(np.random.multivariate_normal(L[i][0], L[i][1], n).T)
        x=np.hstack((x,Liste_point[i][0])) # on concatene les abscisse des clust 1 et 3 
        y=np.hstack((y,Liste_point[i][1])) # pareil mais les ordonnées
    jeu_donnee=np.vstack((x,y)).T# on obtient le tableau (x,y)
    #on insere leur identité (quel cluster ils sont) res: tableau (x,y,id)
    b=np.ones(np.shape(jeu_donnee)[0])
    b[:n]=b[:n]*(-1)
    jeu_donnee=np.insert(jeu_donnee,len(jeu_donnee[1]),b,axis=1) 
    return(jeu_donnee)

def quantity_err(Classifieur,jeu_donnee,tab_err=False):
    '''prend une liste de Classifieur(sous la forme f(x)) et un jeu de donnee en entrée pour renvoyer les quantité n0,n1,...,m1,m0 associé
    à la Table de verité, possibilité d'avoir les tx d'erreur [0,1] de chaque classifieurs si tab_err=True'''
    n=len(Classifieur)
    quantites=np.zeros(2**n) 
    table_0_1=np.zeros([len(jeu_donnee),0]) # Va contenir la configuration de classification pour tt les points du jeu donne
    
    #Err pour savoir si ils sont faibles ou non.
    Err=[]
    
    i=0
    for f in Classifieur:
        #on regarde la ou le classifieur i dit -1 si faux, 1 si vrai puis on utilise la transfo x->(x+1)/2 
        #pour transformer -1 et 1 en 0 et 1 respectivement
        resClassifieur_i=(f(jeu_donnee[:,0],jeu_donnee[:,1])*jeu_donnee[:,2]+1)/2
        table_0_1=np.insert(table_0_1,i,resClassifieur_i,axis=1)
        i+=1
        Err.append(1-np.sum(resClassifieur_i)/len(jeu_donnee))
    # res va associé au ieme point du jeu de donnée sa configuration de Classification
    #pensez au flip car on veut [8,4,2,1] et non [1,2,4,8]
    res=np.dot(table_0_1,2**np.flip(np.arange(n)))
    # Maintenant on parcours tt les points pour savoir combien de points il y a pour chaque configuration de Classifieur
    for x in res:
        quantites[int(x)]+=1
    if tab_err:
        return([quantites,Err])
    else:
        return(quantites)

def quantity(Classifieur,jeu_donnee):
    '''prend un Tableau de Classifieur (i.e les [[a,b],[a1,b1],...]) tq f(x)=sign(x1-(ax0+b)) et un jeu de donnee en entrée pour renvoyer les quantité n0,n1,...,m1,m0 associé
    à la Table de verité'''
    n=len(Classifieur)
    quantites=np.zeros(2**n) 
    table_0_1=np.zeros([len(jeu_donnee),0]) # Va contenir la configuration de classification pour tt les points du jeu donne
    for i in range(n):
        a=Classifieur[i][0]
        b=Classifieur[i][1]
        #on regarde la ou le classifieur i dit -1 si faux, 1 si vrai puis on utilise la transfo x->(x+1)/2 
        #pour transformer -1 et 1 en 0 et 1 respectivement
        resClassifieur_i=(np.sign(jeu_donnee[:,1]-(jeu_donnee[:,0]*a+b))*jeu_donnee[:,2]+1)/2
        table_0_1=np.insert(table_0_1,i,resClassifieur_i,axis=1)
    # res va associé au ieme point du jeu de donnée sa configuration de Classification
    #pensez au flip car on veut [8,4,2,1] et non [1,2,4,8]
    res=np.dot(table_0_1,2**np.flip(np.arange(n)))
    # Maintenant on parcours tt les points pour savoir combien de points il y a pour chaque configuration de Classifieur
    for x in res:
        quantites[int(x)]+=1
    return(quantites)

def Existence_Unicite(quantite,nb_class):
    """quantite: tableau des [n0,m0,....]    nb_class: nombre de classifieurs faibles,
    Return True si il existe un nb_class-uplet tq n_j*m_j !=0 pour tout n,m dans le nb_class-uplet"""
    n=len(quantite)
    mid=int(n/2)
    non_nul=0
    for i in range(mid):
        if(quantite[i]*quantite[n-i-1] != 0):
            non_nul+=1
        if(non_nul>nb_class):
            return True
    return False

def faible_and_exi_uni(L_Classifieur,S):
    """L_Classifieur: list des foncitons de classification et S: jeu de donnée
    Return True si il y a  unique minimum, False sinon"""
    nb_classifieur=len(L_Classifieur)
    outil=quantity_err(L_Classifieur,S,True)
    quantite=outil[0]
    err=outil[1]
    if(err<[1/2]*nb_classifieur):
        return(Existence_Unicite(quantite,nb_classifieur))
    else:
        #print(err)
        #print("Classifieurs non faibles")
        return(False)

## CAS DIMENSION 2
def find_mediatrice(A,B):
    """Trouve l'équation de la médiatrice des points A et B """
    x1=A[0]
    y1=A[1]
    x2=B[0]
    y2=B[1]
    if(x1 !=x2 and y1!=y2):
        x_m=(x1+x2)/2
        y_m=(y1+y2)/2
        a_droite=(y2-y1)/(x2-x1)
        #determinons les coefficients de la droite mediatrice
        a_med=1/a_droite
        b_med=y_m-a_med*x_m
    else:
        a_med=0
        b_med=0
    return([a_med,b_med])

def Make_classifieur_faible_med(n,jeu_donnee):
    Classifieur=np.zeros((n,2))
    #nb_point=len(jeu_donnee)
    n_par_clust=int(len(jeu_donnee)/2)
    clust1=jeu_donnee[:n_par_clust]
    clust2=jeu_donnee[n_par_clust:]
    
    for i in range(n):
        err=1
        while(err>0.5):
            indice=rd.randrange(n_par_clust)
            A=clust1[indice][:2]
            B=clust2[indice][:2]
            Classifieur[i]=find_mediatrice(A,B)
            a=Classifieur[i][0]
            b=Classifieur[i][1]
            bonne_prediction=np.sum((np.sign(jeu_donnee[:,1]-(jeu_donnee[:,0]*a+b))*jeu_donnee[:,2]+1)/2)
            err=1-bonne_prediction/len(jeu_donnee)
    return(Classifieur)

def Make_good_classifieur_med(nb_class,S,ite_max=1000):
    for i in range(ite_max):
        # clacul de nb_class classifieurs faibles aléatoires
        Classifieur=Make_classifieur_faible_med(nb_class,S)
        #calcul des quantités
        quantite=quantity(Classifieur,S)
        
        # Test d'hypothese sur les classsifieurs
        if(Existence_Unicite(quantite,nb_class)): # les Classifieurs verifient les conditions d'unicité et d'existence
            return([Classifieur,quantite])
    
    # On a pas trouvé de CLassifieur permettant l'unicité et l'existence en ite_max iteration....
    print("Pas de bon classifieur")
    return(False)

##################################################################################
############ DEFENITION DE LA FONCTION C_{\eta}(x) ET DE SES DERIVEES ############
##################################################################################

def Make_C_etha(phi,etha):
    """phi etant x-> exp(-x) dans notre étude, et etha
    Retourne la fonciton C definie dans le poly"""
    def C(x):
        """x doit etre un scalaire car C(x)=etha*phi(x)+(1-etha)*phi(-x)"""
        res=etha*phi(x)+(1-etha)*phi(-x)
        return(res)
    return(C)

def Make_dC_etha(dphi,etha):
    """dphi est simplement la derivé de phi dans C_etha et etha doit etre le meme que dans C_etha
    Retourne la fonction derivé par apport à x de C(x)"""
    def dC(x):
        """x doit etre un scalaire car C'(x)=etha*phi'(x)-(1-etha)*phi'(-x)"""
        return(etha*dphi(x)-(1-etha)*dphi(-x))
    return(dC)

def Make_ddC_etha(ddphi,etha):
    def ddC(x):
        return(etha*ddphi(x)+(1-etha)*ddphi(-x))
    return(ddC)

#################################################################################
############################## FONCTION COUT CONVEXIFIE #########################
#################################################################################



###############################################################################
####################### GRADIENT FONCTION COUT CONVEXIFIE #####################
###############################################################################

