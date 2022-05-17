import numpy as np
import matplotlib.pyplot as plt
import random as rd
from math import sqrt,log,exp
from tqdm import tqdm

######################################################################
############## FONCTION CREATION JEU DONNEES #########################
######################################################################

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
    b[:len(n)]=b[:len(n)]*(-1)
    jeu_donnee=np.insert(jeu_donnee,len(jeu_donnee[1]),b,axis=1) 
    return(jeu_donnee)

############# FONCTION TROUVE BOITE QUI CONTIENT LE JEU DE DONNEE########
def find_boite(jeu_donnee:np.ndarray):
    """Renvoie à partir d'un jeu de donnée definie par la fonction Make_jeu_donnee, la 'boite' 
    ou se trouve ce jeu de donnee.
    boite[:,i] donne [min max] de la i-eme composante """
    dim=len(jeu_donnee[0])-1
    min=np.amin(jeu_donnee[:,:dim],axis=0)
    max=np.amax(jeu_donnee[:,:dim],axis=0)
    boite=np.vstack((min,max))
    return(boite)
######################################################################
################# FONCTION CREATION TABLE DE VERITE ##################
######################################################################

def Make_table_verite(n):
    """creation de la table de verité mais pour les -X_j j in J"""
    form='0'+str(n)+'b'
    table_verite=[list(format(x,form)) for x in range(2**(n-1))]
    # conversion de chaque elements en int
    table_verite=np.array([[-1 if x=='0' else int(x)  for x in value] for value in table_verite]) 
    #table_verite=np.concatenate((table_verite,table_verite[::-1]*(-1)),axis=0)
    return(table_verite)


######################################################################
############ FONCTION CREATION QUANTITE LOGIQUE n0,m0.... ############
######################################################################

############## Via tableau [[a,b],...] ######################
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

############# Via liste de CLassifieurs [f(x),..] ############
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

def print_quantity(quantite):
    n=len(quantite)
    mid=int(n/2)
    nb_classifieur=int(log(len(quantite))/log(2))
    Table_verite=Make_table_verite(nb_classifieur)
    for i in range(mid):
        print("n_"+str(Table_verite[i])+" : "+str(quantite[i]))
        print("m_"+str((-1)*Table_verite[i])+" : "+str(quantite[n-i-1]))

def print_quantity_tree(quantite):
    n=len(quantite)
    mid=int(n/2)
    nb_classifieur=int(log(len(quantite))/log(2))
    Table_verite=Make_table_verite(nb_classifieur)
    for i in range(mid):
        print("n_"+str(Table_verite[i])+" : "+str(quantite[i]))
    for j in range(mid):
        print("m_"+str((-1)*Table_verite[mid-j-1])+" : "+str(quantite[mid+j]))
######################################################################
##### EXISTENCE, UNICITE DU MINIMUM ET FAIBLESSE DES CLASSIFIEURS ####
######################################################################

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

##############################################################################
################# CREATION CLASSIFIEUR FAIBLES GOOD ##########################
##############################################################################

# Creer un seul classifieur hasardeux
def Make_1classifieur_Rn(jeu_donnee:np.ndarray,dim:int):
    boite=find_boite(jeu_donnee)         # on sait ou sont les donnees
                                         # On tire n points dans cette boite tq la matrice definie est inversible
    min=boite[0][:]                      # vecteur des minimum sur es composantes
    ecart=boite[:][1]-boite[:][0]        # vecteur ecart sur tte les composantes
    A=np.zeros([dim,dim])
    while(np.linalg.det(A)==0):
        I=np.random.random([dim,dim])
        A=I*ecart-min                   # on a ainsi nos n point rangé sur chaque ligne de la matrice
        second_membre=A[:,(dim-1)]      # on recupere les xn pour ecrire sous la forme y=ax+b au lieu de ay+bx+c=0
        A[:,(dim-1)]=1                  # [:,dim-1] va chercher la dernier colonne de A la ou sont les dernieres coordonnés des points 
    # On doit resoudre le systeme Ax=y pour trouver les coeff de notre hyperplan 
    M=np.linalg.inv(A)
    sol=np.dot(M,second_membre)
    L=sol[:dim-2]
    b=sol[dim-1]
    def G(x,L=L,b=b):
        # Vectorisé, si tableau de point on retrouve a la fin la liste des resultats
        return(np.sign(x[dim-1]-(np.dot(x[:(dim-2)],L)+b)))
    return G

# creer n classifieurs hasardeux sous la forme [G1(x),G2(x),...]
def Make_nclassifieurs_Rn(nb:int,jeu_donnee:np.ndarray):
    dim=int(len(jeu_donnee[0])-1)    # si on enleve l'appartenance au cluster, on retrouve le vecteur position
    Classifieur=[]
    i=1
    while(i<nb):
        G=Make_1classifieur_Rn(jeu_donnee,dim)
        Classifieur.append(G)
        i=i+1
    return Classifieur

# On creer des classifieurs verifiant les proprietés voulues
def Make_goods_nclassifieurs_weak_Rn(nb_classifieur:int,jeu_donnee:np.ndarray,cadran=[]):
    """"Creer nb_classifieur dans une list qui verifie l'hypothése de faiblesse et le théoreme
    pour obtenir un minimum
    cadran est optionnel mais permet de donner la boite ou se trouve l'etude afin de diminuer grandement
    le temps de recherche des classifieurs"""
    Classifieurs=[]
    Test=False
    while(not(Test)):
        #On refait des nouveaux claassifieurs
        #on regarde si ils sont faibles et si on va voir existence,uni du min de R2
        Classifieurs=Make_nclassifieurs_Rn(nb_classifieur,jeu_donnee)
        Test=faible_and_exi_uni(Classifieurs,jeu_donnee)

    return Classifieurs
##########################################################
######### CREATION CLASSIFIEUR VIA MEDIATRICE ############
##########################################################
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


###################################################################################
#CONVERSION TABLEAUX DE CLASSIFIEUR [[a,b],...] EN LISTE DE CLASSIFIEUR [f(x),..] #
###################################################################################

def Classifieur_ab_to_vec_fonc(Classifieur):
    """/!\ seulement cas 2D
    Classifieur: tableau des [a,b] des différents classifieurs,
    Return Liste de Clasifieur sous la forme [f(x),...]"""
    L=[]
    for x in Classifieur:
        def classifieur(x1,y,x=x):
            return(np.sign(y-(x1*x[0]+x[1])))
        L.append(classifieur)
    return(L)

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

def Make_fonction_cout_2(phi,jeu_donnee,L_Classifieur):
    quantite=quantity_err(L_Classifieur,jeu_donnee)
    mid=int(len(quantite)/2)
    n=quantite[:mid]
    m=quantite[mid:]
    
    nbr_classifieur=len(L_Classifieur)
    table=Make_table_verite(nbr_classifieur)
    def R2(beta):
        somme=0
        for i in range(mid):
            if((n[i]+m[mid-i-1])==0):
                somme+=0
            else:
                eta=m[mid-i-1]/(n[i]+m[mid-i-1])
                C=Make_C_etha(phi,eta)
                somme+=(n[i]+m[mid-i-1])*C(-np.dot(beta,table[i]))
                # Attention, -np.dot(beta,table[i]) = X_i
        return(somme/len(jeu_donnee))
    return(R2)

###############################################################################
####################### GRADIENT FONCTION COUT CONVEXIFIE #####################
###############################################################################

def Make_tab_dR2(dphi,quantite):
    """renvoie le vecteur gradient de R2"""
    dR=[]
    taille_jeu_donne=np.sum(quantite)
    #print(len(quantite))
    nb_classifieur=int(log(len(quantite))/log(2)) # car len(quantitee)=2**(len(classifieur))
    mid=int(len(quantite)/2)
    n=quantite[:mid]
    m=quantite[mid:]
    table=Make_table_verite(nb_classifieur)
    
    for j in range(nb_classifieur):
        def func(beta,j=j):
            somme=0
            for i in range(mid):
                if((n[i]+m[mid-i-1])==0):
                    somme+=0
                else:
                    eta=m[mid-i-1]/(n[i]+m[mid-i-1])
                    dC=Make_dC_etha(dphi,eta)
                    somme+=(n[i]+m[mid-i-1])*dC(-np.dot(beta,table[i]))*(-table[i][j])
                    #/!\ -table[i][j] car on a les -X_j dans notre table
                    #/!\ -np.dot(beta,table[i])=X_j
            return(somme/taille_jeu_donne)
        dR.append(func)
    return(dR)


def Make_dR2_dbi_pi(dR2,beta,i):
    """Fonction qui va nous renvoyer la fonction partielle en i de la ieme composante du vecteur gradient de dR2"""
    def dR2_dbi_pi(x,i=i):
        """On créer notre fonction partielle donx x est la i-ème composante du vecteur beta"""
        beta[i]=x
        return((dR2[i])(beta))
    return(dR2_dbi_pi)

##############################################################################
################# DERIVEE SECONDE DES FONCTIONS COMPOSANTES DE R2 ############
##############################################################################

def Make_tab_ddR2(ddphi,quantite):
    ddR=[] 
    taille_jeu_donne=np.sum(quantite)
    mid=int(len(quantite)/2)
    n=quantite[:mid]
    m=quantite[mid:]
    n_classifieur=int(log(len(quantite))/log(2))
    table=Make_table_verite(n_classifieur)
    
    for i in range(n_classifieur):
        def func(beta,i=i):
            somme=0
            for i in range(mid):
                if ((n[i]+m[mid-i-1]) == 0):
                    somme+=0
                else:
                    eta=m[mid-i-1]/(n[i]+m[mid-i-1])
                    ddC=Make_ddC_etha(ddphi,eta)
                    somme+=(n[i]+m[mid-i-1])*ddC(-np.dot(beta,table[i]))
            return(somme/taille_jeu_donne)
        ddR.append(func)
    return(ddR)


def Make_ddR2_dbi2_pi(ddR2,beta,i):
    """Fonction qui va nous renvoyer la fonction partielle en i de la derivé partielle en i"""
    def ddR2_dbi2_pi(x,i=i):
        """On créer notre fonction partielle donx x est la i-ème composante du vecteur beta"""
        beta[i]=x
        return((ddR2[i])(beta))
    return(ddR2_dbi2_pi)

###########################################################
######################## NEWTON 1D ########################
###########################################################

def Newton_1D(func,dfunc,x0,epsi=10**(-4),ite_max=100000):
    """func: focntion à minimiser,
    dfunc: sa dérivée,
    x0: point de départ,
    epsi: précision,
    ite_max: nbr d'iteration max pour la boucle"""
    x=x0
    ite=0
    while((ite<ite_max) and (np.abs(func(x))>epsi)):
        x=x-func(x)/dfunc(x)
        ite+=1
    return(x)

##########################################################
########### ALGORITHME DE RELAXTION POUR PHI #############
##########################################################

def Relaxation_Newton1D(dphi,ddphi,L_Classifieur,jeu_donnee,x0,epsi=10**(-4)):
    """ trouve le minimum de la fonciton cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification"""
    x=x0
    quantite=quantity_err(L_Classifieur,jeu_donnee)
    # Tableau des derivé premiere seconde partielle
    dfunc_tab=Make_tab_dR2(dphi,quantite)
    ddfunc_tab=Make_tab_ddR2(ddphi,quantite)
    ite=0
    norm_grad=1
    while(ite<int(1/epsi) and (sqrt(norm_grad)>epsi)):
        for i in range(len(x0)):
            #on construit la fonction partielle par apport à la i-ème composante ainsi que sa derivé
            dfunc_i=Make_dR2_dbi_pi(dfunc_tab,x,i)
            ddfunc_i=Make_ddR2_dbi2_pi(ddfunc_tab,x,i)
            x[i]=Newton_1D(dfunc_i,ddfunc_i,x[i])
        ite+=1
        norm_grad=0
        for f in dfunc_tab:
            norm_grad+=(f(x))**2
    print("La 'norm' du gradient de R2 est de : "+str(norm_grad))
    print("Il a fallu "+str(ite)+" iteration(s)")
    return(x)

############### Minimum obtenu en jouant sur le tableau des valeurs logiques ############

def Relaxation_Newton1D_quantite(dphi,ddphi,quantite,x0,epsi=10**(-5)):
    x=x0;
    # Tableau des derivé premiere seconde partielle
    dfunc_tab=Make_tab_dR2(dphi,quantite)
    ddfunc_tab=Make_tab_ddR2(ddphi,quantite)
    ite=0
    norm_grad=1
    while(ite<int(1/epsi) and (sqrt(norm_grad)>epsi)):
        for i in range(len(x0)):
            #on construit la fonction partielle par apport à la i-ème composante ainsi que sa derivé
            dfunc_i=Make_dR2_dbi_pi(dfunc_tab,x,i)
            ddfunc_i=Make_ddR2_dbi2_pi(ddfunc_tab,x,i)
            x[i]=Newton_1D(dfunc_i,ddfunc_i,x[i])
        ite+=1
        norm_grad=0
        for f in dfunc_tab:
            norm_grad+=(f(x))**2
    print("La 'norm' du gradient de R2 est de : "+str(norm_grad))
    print("Il a fallu "+str(ite)+" iteration(s)")
    return(x)
    return(x)

######################################################
############## CLASSIFIEUR RESULTANT #################
######################################################

################### Via tableau [[a,b],...]  #####################

def Classifieur_resultant(Beta,Classifieur):
    def C(jeu_donnee):
        """prend n'importe quelle sous ensemble du jeu de donné utilisé pour construire Beta et Classifieur et renvoie
        sa Classification pour chaque point du jeu de donnée"""
        # Attention on reshape pour avoir des tableaux shape (R,1) au lieu de (R,) pour pouvoir concatener
        temp=(np.sign(jeu_donnee[:,1]-(jeu_donnee[:,0]*Classifieur[0][0]+Classifieur[0][1]))).reshape(len(jeu_donnee),1)
        for i in range(1,len(Classifieur)):
            tab_Classi=(np.sign(jeu_donnee[:,1]-(jeu_donnee[:,0]*Classifieur[i][0]+Classifieur[i][1]))).reshape(len(jeu_donnee),1)
            temp=np.concatenate((temp,tab_Classi),axis=1) 
        return(np.sign(np.dot(temp,Beta)))
    return C

############## Via liste de CLassifieurs [f(x),..] ###############

def relaxation_exp(jeu_donnee:np.ndarray,L:list,x0:list):
    def phi(x):
        return(exp(-x))
    def dphi(x):
        return(-exp(-x))
    
    
    beta_opti=Relaxation_Newton1D(dphi,phi,L,jeu_donnee,x0)
    return(beta_opti)