
import matplotlib.pyplot as plt
import random as rd
from math import sqrt,exp,log,log10
from print import *
#print import log et np mais aussi les fonctions tel que Make_table et les fonctions de print et de reorganisation de tableau

######################################################################
############## FONCTION CREATION JEU DONNEES #########################
######################################################################

# def Make_jeu_donnee(L,n):
#     """Liste est une liste de la forme : [[mu1 Cov1],[mu2 cov2],...]
#     et n est le nombre de point de chaque cluster que l'on veut simuler
#     Return un tableau n*len(L) avec pour chaque ligne, les coordonnées du point
#     et son appartenance au cluster (cas à 2 cluster :+1 ou -1)
#     /!\ Fonctionne que pour 2 cluster (Pb pour creation de b)"""
#     Liste_point=[]
#     x=[]
#     y=[]
#     for i in range(len(L)):
#         Liste_point.append(np.random.multivariate_normal(L[i][0], L[i][1], n).T)
#         x=np.hstack((x,Liste_point[i][0])) # on concatene les abscisse des clust 1 et 3 
#         y=np.hstack((y,Liste_point[i][1])) # pareil mais les ordonnées
#     jeu_donnee=np.vstack((x,y)).T# on obtient le tableau (x,y)
#     #on insere leur identité (quel cluster ils sont) res: tableau (x,y,id)
#     b=np.ones(np.shape(jeu_donnee)[0])
#     b[:n]=b[:n]*(-1)
#     jeu_donnee=np.insert(jeu_donnee,len(jeu_donnee[1]),b,axis=1) 
#     return(jeu_donnee)


# NEW VERSION .... PEUT GERER R^n
def Make_jeu_donnee(L,n):
    """Liste est une liste de la forme : [[mu1 Cov1],[mu2 cov2],...]
    et n est le nombre de point de chaque cluster que l'on veut simuler
    Return un tableau n*len(L) avec pour chaque ligne, les coordonnées du point
    et son appartenance au cluster (cas à 2 cluster :+1 ou -1)
    /!\ Fonctionne que pour 2 cluster (Pb pour creation de b)"""
    Liste_point=[]
    jeu_donnee=np.random.multivariate_normal(L[0][0], L[0][1], n)        # on initialise avec le premier cluster pour donner la bonne shape à jeu_donnee
    for i in range(1,len(L)):
        Liste_point=np.random.multivariate_normal(L[i][0], L[i][1], n)
        jeu_donnee=np.vstack((jeu_donnee,Liste_point))
    b=np.ones(np.shape(jeu_donnee)[0])
    b[:n]=b[:n]*(-1)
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
    m=len(Classifieur)
    dim=len(jeu_donnee[0])-1
    quantites=np.zeros(2**m) 
    table_0_1=np.zeros([len(jeu_donnee),0]) # Va contenir la configuration de classification pour tt les points du jeu donne
    
    #Err pour savoir si ils sont faibles ou non.
    Err=[]
    
    i=0
    for f in Classifieur:
        #on regarde la ou le classifieur i dit -1 si faux, 1 si vrai puis on utilise la transfo x->(x+1)/2 
        #pour transformer -1 et 1 en 0 et 1 respectivement
        resClassifieur_i=(f(jeu_donnee[:,:dim])*jeu_donnee[:,dim]+1)/2
        table_0_1=np.insert(table_0_1,i,resClassifieur_i,axis=1)
        i+=1
        Err.append(1-np.sum(resClassifieur_i)/len(jeu_donnee))
    # res va associé au ieme point du jeu de donnée sa configuration de Classification
    #pensez au flip car on veut [8,4,2,1] et non [1,2,4,8]
    res=np.dot(table_0_1,2**np.flip(np.arange(m)))
    # Maintenant on parcours tt les points pour savoir combien de points il y a pour chaque configuration de Classifieur
    for x in res:
        quantites[int(x)]+=1
    
    if tab_err:
        return([quantites,Err])
    else:
        return(quantites)


def quantity_config_et_quant(Classifieur,jeu_donnee,tab_err=False):
    '''prend une liste de Classifieur(sous la forme f(x)) et un jeu de donnee en entrée pour renvoyer les quantité n0,n1,...,m1,m0 associé
    à la Table de verité, possibilité d'avoir les tx d'erreur [0,1] de chaque classifieurs si tab_err=True'''
    m=len(Classifieur)
    dim=len(jeu_donnee[0])-1 
    table_0_1=np.zeros([len(jeu_donnee),0]) # Va contenir la configuration de classification pour tt les points du jeu donne
    quantites=np.zeros(2**m) 

    i=0
    for f in Classifieur:
        #on regarde la ou le classifieur i dit -1 si faux, 1 si vrai puis on utilise la transfo x->(x+1)/2 
        #pour transformer -1 et 1 en 0 et 1 respectivement
        resClassifieur_i=(f(jeu_donnee[:,:dim])*jeu_donnee[:,dim]+1)/2
        table_0_1=np.insert(table_0_1,i,resClassifieur_i,axis=1)
        i+=1
    
    res=np.dot(table_0_1,2**np.flip(np.arange(m)))
    # Maintenant on parcours tt les points pour savoir combien de points il y a pour chaque configuration de Classifieur
    for x in res:
        quantites[int(x)]+=1
    # res va associé au ieme point du jeu de donnée sa configuration de Classification
    return([table_0_1,quantites])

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
    """L_Classifieur: list des fonctions de classification et S: jeu de donnée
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
    """Description
            INPUT :
                    n_class: nombre de classifieur faibles voulu
                    S: jeu de donnée de la forme [[x1,y1],[x2,y2],...] ou x_i appartient à R^2 et y_i est la classe de x_i
                    ite_max=1000 : nomnbre max d'iteration si on trouve pas une liste de classifieur verifiant l'unicité du min
            OUTPUT :
                    Si pas trouvé de classifieur en ite_max iteration renvoie False et print Pas de bon classifieur
                    Sinon renvoie la liste des classifieurs et des quantites associé
    """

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


## CAS R^d
def find_plan_median(A,B):
    """Description
                INPUT :
                        A,B : deux points de R^n distinct

                OUTPUT :
                        liste des coefficients du plan sous la forme [vec_normal,d]
                        qui definie l'hyperplan de la maniere suivante :
                        x \in H si <vec_normal,x>=d
    """
    M=(A+B)/2
    MB=B-M
    vec_normal=MB
    d=np.dot(vec_normal,M)  # M \in H donc permet de trouver d
    return([vec_normal,d])

def Make_classifieur_faible_med_Rn(m,jeu_donnee):
    """description
                    INPUT :
                            m : nombre de classifieurs voulu
                            jeu_donne : sous la forme [[x_i,y_i]...] où x_i \in R^n et y_i \in {-1,1}
                    OUTPUT :
                            
    """
    dim=len(jeu_donnee[0])-1    # recuperer la dimension de R^dim
    Classifieur=[]  # on vas tcoker le vec_normal et d pour les m classifieurs
    #nb_point=len(jeu_donnee)
    nclust1=int(np.sum((jeu_donnee[:,dim]+1)/2))  #/!\ cas 2 custers
    for i in range(m):
        err=1
        while(err>0.5):
            indice=rd.randrange(nclust1)
            indice2=rd.randrange(nclust1,len(jeu_donnee)) # va chercher pont du second clust
            #print(str(indice)+"..."+str(indice2))
            A=jeu_donnee[indice,:dim]   # point clust 1
            B=jeu_donnee[indice2,:dim]  # point clust 2
            Class_hasard=find_plan_median(A,B)              # tire un classifieur au hasard on regarde si il est bon et aprés on l'ajoute à la liste
            vec_normal=Class_hasard[0]
            #print(vec_normal)
            d=Class_hasard[1]
            bonne_prediction=np.sum((np.sign(np.dot(jeu_donnee[:,:dim],vec_normal)-d)*jeu_donnee[:,dim]+1)/2)   # hyperplan verifie ax+by+cz+...=d donc en dessous sigifie inf à d et au dessus sup à d
            err=1-bonne_prediction/len(jeu_donnee)
            #print(".."+str(err)+"..")
        Classifieur.append(Class_hasard)
    return(Classifieur)

def Make_good_classifieur_medRn(nb_class,S,ite_max=1000):
    """Description
            INPUT :
                    n_class: nombre de classifieur faibles voulu
                    S: jeu de donnée de la forme [[x1,y1],[x2,y2],...] ou x_i appartient à R^n et y_i est la classe de x_i
                    ite_max=1000 : nomnbre max d'iteration si on trouve pas une liste de classifieur verifiant l'unicité du min
            OUTPUT :
                    Si pas trouvé de classifieur en ite_max iteration renvoie False et print Pas de bon classifieur
                    Sinon renvoie la liste des classifieurs et des quantites associé
    """

    for i in range(ite_max):
        # clacul de nb_class classifieurs faibles aléatoires
        Classifieurvec=Make_classifieur_faible_med_Rn(nb_class,S)
        Classifieur=Classifieur_ab_to_vec_foncRn(Classifieurvec)
        #calcul des quantités
        quantite=quantity_err(Classifieur,S)
        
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

# CAS R^n

def Make_hyperplan(M,d):
	def hyperplan(x,vec_normal=M,d=d):
		return(np.sign(np.dot(x,vec_normal)-d))
	return(hyperplan)

def Classifieur_ab_to_vec_foncRn(Classifieur):
    """Description
    Classifieur: tableau des [vec_normal,d] des différents classifieurs,
    Return Liste de Classifieur sous la forme [f(x),...]"""
    L=[]
    for Class in Classifieur:
        def hyperplan(x,vec_normal=Class[0],d=Class[1]):
            return(np.sign(np.dot(x,vec_normal)-d))
        L.append(hyperplan)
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
                # Attention, C_eta(-aXj), eta=m/(n+m) est pareil que C_eta(aXj), eta=n/(n+m)
        return(somme/np.sum(quantite))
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
                    #/!\ -table[i][j] car on a les X_j dans notre table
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
############## JACOBIEN DE LA FONCTION COUT ###############
###########################################################

def Make_Jacobien(ddphi,quantite):
    """ 
        INPUT :
                ddphi : derivé seconde de la fonction de classification
                quantite : tableau de quantite ( non trié !!!!)
    
        OUTPUT :
                Jacobien : taille (1*nbr_classifieur) qui contient les dérivés secondes partielles dans une liste
                            Jacobien[i+j-2]=d^2 R2/db_i*db_j"""

    nb_donnee=np.sum(quantite)
    mid=int(len(quantite)/2)
    n=quantite[:mid]
    m=quantite[mid:]
    n_classifieur=int(log(len(quantite))/log(2))
    table=Make_table_verite(n_classifieur)
    Jacobien=[]
    for i in range(n_classifieur):
        for j in range(n_classifieur):
            def func(beta,i=i,j=j):
                somme=0
                for k in range(mid):
                    if ((n[k]+m[mid-k-1]) == 0):
                        somme+=0
                    else:
                        eta=m[mid-k-1]/(n[k]+m[mid-k-1])
                        ddC=Make_ddC_etha(ddphi,eta)
                        somme+=(n[k]+m[mid-k-1])*ddC(-np.dot(beta,table[k]))*(-table[k][i])*(-table[k][j])
                        #-np.dot(beta,table[k]) =X_k
                        #(-table[k][i])*(-table[k][j]) = d^2X_k/db_i*db_j
                return(somme/nb_donnee)
            Jacobien.append(func)
    return(Jacobien)

def eval_Jacobien(Jac,x):
    """
        INPUT : 
                Jac : liste des derivées partielles secondes obtenues via Make_Jacobien
                x   : valeur de R^n ou n est le nombre de classifieurs
        OUTPUT :
                Jacobien_val : tableau n*n de valeur du jacobien évalué en x"""
    n=len(x)               
    Jacobien=np.resize(Jac,(n,n))
    Jacobien_val=np.zeros([n,n])
    for i in range(n):
        for j in range(n):
            Jacobien_val[i,j]=Jacobien[i,j](x)
    return(Jacobien_val)

###########################################################
######################## NEWTON 1D ########################
###########################################################

def Newton_1D(func,dfunc,x0,epsi=10**(-8),ite_max=100000):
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

def Relaxation_Newton1D(phi,dphi,ddphi,L_Classifieur,jeu_donnee,x0,R2_min=False,epsi=10**(-8),tab_val=False):
    """ trouve le minimum de la fonciton cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification
    Boucle while à pour condition ite<log(1/epsi) (voir cours lafitte)"""
    x=x0
    nmax=int(log(1/epsi))  # pour atteindre presicision epsi on a besoin de nmax iteration
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_R2_x=np.zeros(nmax)   # on va entreposer les valeurs de R2(x_n)
    quantite=quantity_err(L_Classifieur,jeu_donnee)
    sol_exact=np.array(find_sol_exact_3(quantite)) # solution exact explicite (cas 3 classifieurs)
    # Tableau des derivé premiere seconde partielle
    R2=Make_fonction_cout_2(phi,jeu_donnee,L_Classifieur)
    dfunc_tab=Make_tab_dR2(dphi,quantite)
    ddfunc_tab=Make_tab_ddR2(ddphi,quantite)
    ite=0
    norm2_pres=1 # norme2 de la diff entre x_n et sol_exact
    
    while(ite<nmax):
        tab_x[ite]=x
        tab_R2_x[ite]=R2(x)
        for i in range(len(x0)):
            #on construit la fonction partielle par apport à la i-ème composante ainsi que sa derivé
            dfunc_i=Make_dR2_dbi_pi(dfunc_tab,x,i)
            ddfunc_i=Make_ddR2_dbi2_pi(ddfunc_tab,x,i)
            x[i]=Newton_1D(dfunc_i,ddfunc_i,x[i])
        ite+=1
        if(R2_min):
            norm2_pres=np.linalg.norm(np.array(x)-sol_exact)
            print("norme2 à l'iteration "+str(ite)+" : ")
            print(norm2_pres)
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_R2_x,ite])
    else:
        return(x)

def Relaxation_Newton1D_err(phi,dphi,ddphi,L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False,exp_or_logit="True"):
    """ trouve le minimum de la fonciton cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification
    Boucle while à pour condition norm2(erreur)<epsi"""
    
    # Construction des outils necessaires à l'algo
    quantite=quantity_err(L_Classifieur,jeu_donnee)

    # On calcule la solution exacte en fonction de si c'est phi= exp(-x) ou logit(x) par defaut utilise exp(-x)
    if(exp_or_logit): 
        sol_exact=find_sol_exact_3(quantite,False)# solution exacte explicite (cas 3 classifieurs)
    else:
        sol_exact=sol_exact_logit_3(quantite,False)
    
    # Tableau des derivé premiere seconde partielle
    R2=Make_fonction_cout_2(phi,jeu_donnee,L_Classifieur)
    dfunc_tab=Make_tab_dR2(dphi,quantite)
    ddfunc_tab=Make_tab_ddR2(ddphi,quantite)


    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    R2_min=R2(sol_exact)   # Valeur R2(sol_exact)
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_R2_x=np.zeros(nmax)  # on va entreposer les valeurs de R2(x_n)
    tab_norm2_err_R2=np.zeros(nmax) # norme2 de la diff entre R2(x_n) et R2(sol_exact)
    tab_norm2_err=np.zeros(nmax)
    # Valeur initiale
    x=x0 
    norm2_err=1

    # #initialisation 1ere val tableaux
    # tab_x[0]=x0
    # tab_R2_x[0]=R2(x)   
    # tab_norm2_err_R2[0]=np.abs((R2(x0)-R2_min)) # norme2 de la diff entre R2(x_n) et R2(sol_exact)
    ite=0
    while(norm2_err>epsi and ite<nmax):
        print(x)
        tab_x[ite]=x
        tab_R2_x[ite]=R2(x)
        tab_norm2_err_R2[ite]=np.abs((R2(x)-R2_min))
        norm2_err=np.linalg.norm(np.array(x)-np.array(sol_exact))
        tab_norm2_err[ite]=norm2_err
        print(norm2_err)
        for i in range(len(x0)):
            #on construit la fonction partielle par apport à la i-ème composante ainsi que sa derivé
            dfunc_i=Make_dR2_dbi_pi(dfunc_tab,x,i)
            ddfunc_i=Make_ddR2_dbi2_pi(ddfunc_tab,x,i)
            x[i]=Newton_1D(dfunc_i,ddfunc_i,x[i],epsi=epsi/100)
        ite+=1

    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_norm2_err,tab_norm2_err_R2,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)
############### ALGORITHME RELAXATION AVEC MIN SUR COMP EXACT POUR EXP(-X) et sur X_j ############
def Relaxation_exact_3_exp_err(L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """ trouve le minimum de la fonction cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification
    Boucle while avec une convergence sur les X_j par apport à ceux exactes
    N'utilise pas Newton dans l'algo de relaxtion mais une solution explicite
    On resonne avec les X_j au lieu des beta donc x0=2^(nb_classifieur-1)"""
    
    # Construction des outils necessaires à l'algo
    quantite_=quantity_err(L_Classifieur,jeu_donnee)
    #quantite_=[1,2,3,2,1,1,2,3] # pour tester la veracité du programme
    quantite=tableau_reorga_3(quantite_)
    
    X_exact=find_sol_exact_3(quantite_,return_X=True)
    print("sol exact :")
    print(X_exact)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n

    # Valeur initiale
    x=x0 
    norm2_err=np.linalg.norm(np.array(x)-np.array(X_exact))
    tab_err=[norm2_err]

    # #initialisation 1ere val tableaux
    # tab_x[0]=x0
    # tab_R2_x[0]=R2(x)   
    # tab_norm2_err_R2[0]=np.abs((R2(x0)-R2_min)) # norme2 de la diff entre R2(x_n) et R2(sol_exact)
    ite=0
    while(norm2_err>epsi and ite<nmax):
        tab_x[ite]=x 
        print("erreur à l'iteration "+str(ite)+" : "+str(norm2_err))
        for i in range(len(x0)):
            x[i]=1/2*log(func_relaxation_exact3_exp(x,i+1,quantite)) # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        norm2_err=np.linalg.norm(np.array(x)-np.array(X_exact)) # calcul norme 2 de l'erreur entre X à l'étape m et X_exact
        tab_err.append(norm2_err)
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_err,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)

def func_relaxation_exact3_exp(X,j,quantite):
    """
        INPUT:
                X:valeur des (Xi)i>1 à l'etape m
                j:l'indice du Xj qu'on veut calculer pour l'etape m+1 (donc entre 1 et 3)
                quantite: quantite deja trié par tableau_reorga_3 :[n0,n3,n2,n1,m1,m2,m3,m0]
        OUTPUT:
                mj+m0*prod(-X_i!=j)/nj+n0*prod(X_i!=j)
    """
    quotient=0
    n=len(quantite)

    prodnum=quantite[n-1] #m0
    proddeno=quantite[0]  #n0
    X_sansXj=X[:j-1]+X[j:] # on enleve Xj dans le tableau des X
    for x in X_sansXj:
        proddeno=proddeno*exp(x)
        prodnum=prodnum*exp(-x)
    
    nj=quantite[4-j]   #nj 
    mj=quantite[3+j]   #mj  
    quotient=(mj+prodnum)/(nj+proddeno)
    # print("j:"+str(j))
    # print("quotitent :"+str(quotient))
    return(quotient)

############### ALGORITHME RELAXATION AVEC MIN SUR COMP EXACT POUR 3 CLASSIFIEURS POUR EXP(-X) et sur b_j ############
def Relaxation_exact_3_exp_beta(L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """ trouve le minimum de la fonction cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification
    Boucle while avec une convergence sur les X_j par apport à ceux exactes
    N'utilise pas Newton dans l'algo de relaxtion mais une solution explicite
    On resonne avec les beta_j """
    
    # Construction des outils necessaires à l'algo
    quantite_=quantity_err(L_Classifieur,jeu_donnee)
    #quantite_=[1,2,3,2,1,1,2,3] # pour tester la veracité du programme
    quantite=tableau_reorga_3(quantite_)
    
    beta_exact=find_sol_exact_3(quantite_,return_X=False) # sol exacte pour exp
    print("sol exacte beta : "+str(beta_exact))
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n

    # Valeur initiale
    x=x0 
    norm2_err=np.linalg.norm(np.array(x)-np.array(beta_exact))
    tab_err=[norm2_err]

    # #initialisation 1ere val tableaux
    # tab_x[0]=x0
    # tab_R2_x[0]=R2(x)   
    # tab_norm2_err_R2[0]=np.abs((R2(x0)-R2_min)) # norme2 de la diff entre R2(x_n) et R2(sol_exact)
    ite=0
    while(norm2_err>epsi and ite<nmax):
        tab_x[ite]=x 
        print("erreur à l'iteration "+str(ite)+" : "+str(norm2_err))
        #print("beta ite "+str(ite)+" : "+str(x))

        #ON RELAXE
        for i in range(len(x0)):
            x[i]=1/2*log(func_relaxation_exact3_exp_beta(x,i+1,quantite)) # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        norm2_err=np.linalg.norm(np.array(x)-np.array(beta_exact)) # calcul norme 2 de l'erreur entre X à l'étape m et X_exact
        tab_err.append(norm2_err)
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_err,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)

def func_relaxation_exact3_exp_beta(beta,j,quantite):
    """
        INPUT  :
                beta=(b1,b2,b3)
                j=1,2 ou 3 (en fonction de quelle composante on doit minimiser)
                quantite  =[n0,n3,n2,n1,m1,m2,m3,m0] (trié)

        OUTPUT :
                Bj/Aj où 
                    Bj= m0/F+njF+sum_(i=j) mi*F/ai**2
                    Aj= n0F +mj/F +sum(i!=j) (ni*ai**2)/F
    """
    n=len(quantite)
    nj=quantite[4-j]
    mj=quantite[3+j]
    m0=quantite[n-1]
    n0=quantite[0]

    F=1
    #CALCUL DE F=prod(i!=j)a_i
    betasansj=beta[:j-1]+beta[j:]
    for betaj in betasansj:
        F=F*exp(betaj)

    # CALCUL DES BJ AJ
    Bj=m0/F+nj*F
    Aj=n0*F+mj/F

    for i in range(len(beta)): # i va de 0.. 2 et non de 1...3
        if((i+1)!=j):
            Aj=Aj+quantite[4-(i+1)]*F/(exp(beta[i])**2)
            Bj=Bj+quantite[3+(i+1)]*(exp(beta[i])**2)/F
    
    return(Bj/Aj)

########################################################################################
################# ALGO RELAX EXACTE bj N CLASSIFIEURS ##################################
########################################################################################

def Relaxation_exact_exp_beta(L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """description
            Trouve la combinaison lineaire des classifieurs de L_classifieur pour minimiser le risque convexifié
            avec phi(x)=exp(-x)
            On utilise un algorithme exacte de relaxation sur les beta_j """
    def dphi(x):
        return(-exp(-x))
    
    # Construction des outils necessaires à l'algo
    quantite=quantity_err(L_Classifieur,jeu_donnee)  # on veut les quantité en accord avec la table donc non trié
    table_Xj=Make_table_verite(len(x0),entiere=True)  # len(x0) est le nbr de classifieur par def et on la veut entiere

    DR2=Make_tab_dR2(dphi,quantite)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_grad=np.zeros(nmax)
    # Valeur initiale
    x=x0 
    ite=0
    # on initialise la norme du grad avec x0
    grad=[]
    for f in DR2:
        grad.append(f(x))  
    norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)

    while(norm2_grad>epsi and ite<nmax):
        tab_x[ite]=x 
        tab_grad[ite]=norm2_grad
        #print("beta ite "+str(ite)+" : "+str(x))

        #ON RELAXE
        for i in range(len(x0)):
            x[i]=1/2*log(func_relaxation_exact_exp_beta(x,i+1,quantite,table_Xj)) # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        
        # on regarde le gradient de R2 en x
        grad=[]
        for f in DR2:
            grad.append(f(x))  
        norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)
        #print("norme gradient ite"+str(ite)+" : "+str(norm2_grad))
        #print("."+str(norm2_grad))
    
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_grad,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)


def func_relaxation_exact_exp_beta(beta,j,quantite,table_verite):
    BetaSansj=beta[:j-1]+beta[j:]
    signe_bj=table_verite[:,j-1]   # signe_bj stocke les derivés partielles des Xi (rangé comme dans tab_ver) par apport à beta_j
    TableVerSansj=np.delete(table_verite,j-1,1) # supprime la colonne associé au j ieme classifieurs

    Aj=0
    Bj=0
    for i,x in enumerate(signe_bj*(-1)): # *(-1) car phi=exp(-x) et on veut mettre dans Bj les coeff de exp(b_j) et Aj les coeff de exp(-bj)
        if(x==-1):
            Bj=Bj+quantite[i]*exp(-np.dot(TableVerSansj[i],BetaSansj)) # SUM(i où -b_j)(n_i*PROD(k!=j)(exp(+- b_k) asssocié à X_i))
        else :
            Aj=Aj+quantite[i]*exp(-np.dot(TableVerSansj[i],BetaSansj))
    return(Bj/Aj)

############# VERSION AVEC QUANTITE EN ENTREE AU LIEU DES CLASSIFIEURS +JEU DONNEE

def Relaxation_exact_exp_beta_q(quantite,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """description
            Trouve la combinaison lineaire des classifieurs de L_classifieur pour minimiser le risque convexifié
            avec phi(x)=exp(-x)
            On utilise un algorithme exacte de relaxation sur les beta_j 
            INPUT :
                    quantite : tableau des quantités calculé par fonction quantity_err
                    x0 : point de depart.
                    epsi : précision voulu de l'erreur gradient
    """
    def dphi(x):
        return(-exp(-x))
    
    # Construction des outils necessaires à l'algo
    table_Xj=Make_table_verite(len(x0),entiere=True)  # len(x0) est le nbr de classifieur par def et on la veut entiere

    # Creation du vecteur gradient pour approximer l'erreur relative
    DR2=Make_tab_dR2(dphi,quantite)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_grad=np.zeros(nmax)
    # Valeur initiale
    x=x0 
    ite=0
    # on initialise la norme du grad avec x0
    grad=[]
    for f in DR2:
        grad.append(f(x))  
    norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)

    while(norm2_grad>epsi and ite<nmax):
        tab_x[ite]=x 
        tab_grad[ite]=norm2_grad
        #print("beta ite "+str(ite)+" : "+str(x))

        #ON RELAXE
        for i in range(len(x0)):
            x[i]=1/2*log(func_relaxation_exact_exp_beta(x,i+1,quantite,table_Xj)) # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        
        # on regarde le gradient de R2 en x
        grad=[]
        for f in DR2:
            grad.append(f(x))  
        norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)
        #print("norme gradient ite"+str(ite)+" : "+str(norm2_grad))
        #print("."+str(norm2_grad))
    
    #print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_grad,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)



##################### RELAXATION LOGIT EXACTE AVEC ERREUR SUR X ########################

def Relaxation_exact_logit_3(L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """trouve le minimum de la fonction cout convexifié pour une liste de classsifieur, 
    un jeu de donnée et les 2 premieres derivés de la fonction calibré pour la classification
    Boucle while avec une convergence sur les X_j par apport à ceux exactes
    N'utilise pas Newton dans l'algo de relaxtion mais une solution explicite
    On resonne avec les X_j au lieu des beta donc x0=2^(nb_classifieur-1)"""
    
    # Construction des outils necessaires à l'algo
    quantite_=quantity_err(L_Classifieur,jeu_donnee)
    # quantite_=[2,2,3,1,1,2,2,4]
    quantite=tableau_reorga_3(quantite_)
    
    X_exact=sol_exact_logit_3(quantite_,return_X=True)
    print("sol exact :")
    print(X_exact)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations
    tab_x=np.zeros([nmax,int(len(x0))]) # on va entreposer les valeurs de x_n

    # Valeur initiale
    x=x0 
    norm2_err=np.linalg.norm(np.array(x)-np.array(X_exact))
    tab_err=[norm2_err]

    # #initialisation 1ere val tableaux
    # tab_x[0]=x0
    # tab_R2_x[0]=R2(x)   
    # tab_norm2_err_R2[0]=np.abs((R2(x0)-R2_min)) # norme2 de la diff entre R2(x_n) et R2(sol_exact)
    ite=0
    while(norm2_err>epsi and ite<nmax):
        tab_x[ite]=x 
        print(norm2_err)
        for i in range(len(x0)):
            x[i]=log(func_relaxation_exact_logit(x,i+1,quantite)) # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        norm2_err=np.linalg.norm(np.array(x)-np.array(X_exact)) # calcul norme 2 de l'erreur entre X à l'étape m et X_exact
        tab_err.append(norm2_err)
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_err,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)

def func_relaxation_exact_logit(X,j,quantite):
    """
        INPUT:
                X:valeur des (Xi)i>1 à l'etape m
                j:l'indice du Xj qu'on veut calculer pour l'etape m+1 (donc entre 1 et 3)
                quantite: quantite deja trié par tableau_reorga_3
        OUTPUT:
                aj_m+1 definissant le minimum exact de la fonction quadratique à l'étape m+1 pour la j-eme corrdonné
    """
    n=len(quantite)
    mid=int(n/2) # pour penser à remplacer 4 et 3 par mid et mid-1
    nj=quantite[4-j]
    mj=quantite[3+j]
    m0=quantite[n-1]
    n0=quantite[0]
    somme=0
    

    X_sansXj=X[:j-1]+X[j:] # on enleve Xj dans le tableau des X

    prodsansj=1
    for x in X_sansXj:
        prodsansj=prodsansj*exp(x)  
    
    term1=(n0-mj+(nj-m0)/prodsansj)/(n0+nj)
    term2=1/4*((n0-mj+(nj-m0)/prodsansj)/(n0+nj))**2+(m0+mj)/((n0+nj)*prodsansj)
    somme=-1/2*term1+sqrt(term2)
    return(somme)

##########################################################################################
######################### RELAXATION LOGIT EXACTE SUR bj N CLASSIFIEURS ##################
##########################################################################################

def Relaxation_exact_logit_beta(L_Classifieur,jeu_donnee,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """description
            Trouve la combinaison lineaire des classifieurs de L_classifieur pour minimiser le risque convexifié
            avec phi(x)=exp(-x)
            On utilise un algorithme exacte de relaxation sur les beta_j """
    def dlogit(x):
        return((-exp(-x)/(1+exp(-x)))/log(2)) #log(1+e^(-x))=ln(1+e^(-x))/ln(2) puis on derive
    
    # Construction des outils necessaires à l'algo
    quantite=quantity_err(L_Classifieur,jeu_donnee)  # on veut les quantité en accord avec la table donc non trié
    table_Xj=Make_table_verite(len(x0),entiere=True)  # len(x0) est le nbr de classifieur par def et on la veut entiere

    DR2=Make_tab_dR2(dlogit,quantite)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations

    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_grad=np.zeros(nmax)

    # Valeur initiale
    x=x0 
    ite=0
    # on initialise la norme du grad avec x0
    grad=[]
    for f in DR2:
        grad.append(f(x))  
    norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)

    while(norm2_grad>epsi and ite<nmax):
        tab_x[ite]=x 
        tab_grad[ite]=norm2_grad
        #print("beta ite "+str(ite)+" : "+str(x))

        #ON RELAXE
        for i in range(len(x0)):
            x[i]=func_relaxation_exact_logit_beta_opti(x,i+1,quantite,table_Xj,Methode="Newton") # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        
        # on regarde le gradient de R2 en x
        grad=[]
        for f in DR2:
            grad.append(f(x))  
        norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)
        #print("norme gradient ite"+str(ite)+" : "+str(norm2_grad))
        #print("."+str(norm2_grad))
    
    print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_grad,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
        return(x)

# NON VECTORISE /OPTIMISE
def func_relaxation_exact_logit_beta(beta,j,quantite,table_verite):
    BetaSansj=beta[:j-1]+beta[j:]
    signe_bj=table_verite[:,j-1]   # signe_bj stocke les derivés partielles des Xi (rangé comme dans tab_ver) par apport à beta_j
    TableVerSansj=np.delete(table_verite,j-1,1) # supprime la colonne associé au j ieme classifieurs
    def frac_rationelle_aj(ap):
        Aj=0
        Bj=0
        for i,x in enumerate(signe_bj):
            exp_Xi_Sansbeta_j=exp(-np.dot(TableVerSansj[i],BetaSansj))
            if(x==+1):
                Bj=Bj+quantite[i]*(exp_Xi_Sansbeta_j)/(ap+exp_Xi_Sansbeta_j)
            else:
                Aj=Aj+quantite[i]*ap*exp_Xi_Sansbeta_j/(1+ap*exp_Xi_Sansbeta_j)
        return(Bj-Aj)
    #print(".")
    ap=dichotomie_1D(frac_rationelle_aj,0,10000)[0]
    #print("..")
    betap=log(ap)
    return(betap)


# fonctionne avec les aj au lieu des Xj .... OPTIMISE
def func_relaxation_exact_logit_beta_opti(beta,j,quantite,table_verite,Methode="Dichotomie"):
    BetaSansj=beta[:j-1]+beta[j:]
    signe_bj=table_verite[:,j-1]   # signe_bj stocke les derivés partielles des Xi (rangé comme dans tab_ver) par apport à beta_j
    TableVerSansj=np.delete(table_verite,j-1,1) # supprime la colonne associé au j ieme classifieurs
    # INITIALISATION
    BaD=np.zeros(int(len(signe_bj)/2))   # recupere les denominateurs des Bj
    BaN=np.zeros(int(len(signe_bj)/2))   # recupere les numerateurs des Bj 
    AaD=np.zeros(int(len(signe_bj)/2))   # recupere les denominateurs des Aj
    AaN=np.zeros(int(len(signe_bj)/2))   # recupere les numerateurs des Aj
    indexB=0
    indexA=0
    for i,x in enumerate(signe_bj):
        prodex=exp(-np.dot(TableVerSansj[i],BetaSansj))
        if(x==+1):
            
            BaD[indexB]=prodex
            BaN[indexB]=quantite[i]*prodex
            indexB+=1
        else:
            AaD[indexA]=prodex
            AaN[indexA]=quantite[i]*prodex
            indexA+=1
    
    def frac_rationelle_aj(x,AaD=AaD,AaN=AaN,BaD=BaD,BaN=BaN):
        
        B=np.sum(BaN/(x+BaD))
        A=np.sum(x*AaN/(1+x*AaD))
        return(B-A)
    def d_frac_rationelle_aj(x,AaD=AaD,AaN=AaN,BaD=BaD,BaN=BaN):
        dB=np.sum(BaN/(x+BaD)**2)
        dA=np.sum(AaN/(1+x*AaD)+x*AaN*AaD/(1+x*AaD)**2)
        return(dB-dA)
    if(Methode=="Newton"):
        ap=Newton_1D(frac_rationelle_aj,d_frac_rationelle_aj,4)
    else:
        ap=dichotomie_1D(frac_rationelle_aj,0,10000)[0]
    #print("..")
    betap=log(ap)
    return(betap)


########## VERSION AVEC LES QUANTITE AU LIEU DES CLASSIFIEURS + JEU DONNEE

def Relaxation_exact_logit_beta_q(quantite,x0,epsi=10**(-6),nmax=None,tab_val=False):
    """description
            Trouve la combinaison lineaire des classifieurs de L_classifieur pour minimiser le risque convexifié
            avec phi(x)=exp(-x)
            On utilise un algorithme exacte de relaxation sur les beta_j """
    def dlogit(x):
        return((-exp(-x)/(1+exp(-x)))/log(2)) #log(1+e^(-x))=ln(1+e^(-x))/ln(2) puis on derive
    
    # Construction des outils necessaires à l'algo
    table_Xj=Make_table_verite(len(x0),entiere=True)  # len(x0) est le nbr de classifieur par def et on la veut entiere

    DR2=Make_tab_dR2(dlogit,quantite)
    # Creation  des Tableaux
    if (not nmax):
        nmax=int(log(1/epsi))
    # pour atteindre presicision epsi on a besoin de nmax iterations

    tab_x=np.zeros([nmax,len(x0)]) # on va entreposer les valeurs de x_n
    tab_grad=np.zeros(nmax)

    # Valeur initiale
    x=x0 
    ite=0
    # on initialise la norme du grad avec x0
    grad=[]
    for f in DR2:
        grad.append(f(x))  
    norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)

    while(norm2_grad>epsi and ite<nmax):
        tab_x[ite]=x 
        tab_grad[ite]=norm2_grad
        #print("beta ite "+str(ite)+" : "+str(x))

        #ON RELAXE
        for i in range(len(x0)):
            x[i]=func_relaxation_exact_logit_beta_opti(x,i+1,quantite,table_Xj,Methode="Newton") # on met i+1 car commence à 0 donc X_1 est indexé par 0 et etc
        ite+=1
        
        # on regarde le gradient de R2 en x
        grad=[]
        for f in DR2:
            grad.append(f(x))  
        norm2_grad=np.linalg.norm(np.array(grad)) # calcul norme 2 du gradient en x(ite)
        #print("norme gradient ite"+str(ite)+" : "+str(norm2_grad))
        #print("."+str(norm2_grad))
    
    #print("Il a fallu "+str(ite)+" iteration(s)")
    if(tab_val):
        return([tab_x,tab_grad,ite]) #renvoie les valeurs de xn, R2(xn), et err=R2(xn)-R2(sol_exact) et le nbr iteration 
    else:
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

def Make_classifieur_res0(Beta,L_Classifieur):
    """Description
                    INPUT:
                            Classifieurf: liste des classifieurs sous forme [f_1,f_2,f_3,....]
                            beta: vecteur servant à la combinaison lineaire des Classifieurs
                    OUTPUT:
                            Classifieur resultant : sign(beta.Classifieurf)
    PS: cette fonction renvoie un classifieur qui ne peut prendre qu'un seul point en entrée
    """
    def C(x):
        m=len(Beta)
        res=[]
        for i in range(m):
            res.append(L_Classifieur[i](x))
        return(np.sign(np.dot(Beta,res)))


def Make_Classifieur_res1(Classifieurf,beta):
    """Description
                    INPUT:
                            Classifieurf: liste des classifieurs sous forme [f_1,f_2,f_3,....]
                            beta: vecteur servant à la combinaison lineaire des Classifieurs
                    OUTPUT:
                            Classifieur resultant : sign(beta.Classifieurf)
        PS: cette fonction renvoie un classifieur qui peut prendre plusieur point en entrée et renvoyer la prediction de chaque point
    """
    m=len(beta)
    def H(x,m=m,beta=beta):
        res=np.zeros([np.shape(x)[0],m])
        for i in range(len(Classifieurf)):
            res[:,i]=Classifieurf[i](x)
        return(np.sign(np.dot(res,beta)))
    return(H)

######################################################################
#################  CALCUL SOLUTION EXACT POUR EXP VIA T0 CAS 3 CLASSIFIEURS #####################

def dichotomie_1D(func,a,b,nmax=1000,epsi=10**(-10)):
    #methode de dichotomie pour la recherche d'une racine d une fonction fonc
    #sur l'intervalle [A, B] avec une precision de epsilon (sur le residu)
    #PARAMETRES D ENTREE
    #func est la fonction consideree
    k=0
    x0=(a+b)/2;
    tab_iter=np.zeros(nmax)
    while(np.abs(func(x0))>epsi and k<nmax):
        #print("iteration: "+str(k))
        #print("valeur f(x0): "+str(np.abs(func(x0))))
        tab_iter[k]=x0
        if(func(x0)*func(a)>=0):
            a=x0
        else:
            b=x0
        k=k+1
        x0=(a+b)/2
    r=tab_iter[:k]
    #print(len(r))
    return([x0,r])


def Make_L(quantite):
    """/!\ fonctionne seulement dans le cas 3 classifieurs dont l'existence et l'unicité d'un min a été verifié au préalable.
    INPUT : quantite trié [n0,n3,n2,n1,m1,m2,m3,m0]
    OUTPUT : fonction L dont il faudra trouver son 'unique' racine (T0)
    /!\On n'utilise pas cette fonction si un unique couple mj,nj est nul car on a pa besoin de créer L on connait deja les solutions
    """
    # cas n0 m0 =0 non traité
    n=len(quantite)
    mid_q=int(n/2)
    def L(T0):
        prod=T0/2+sqrt((T0/2)**2+quantite[n-1]*quantite[0])
        b=quantite[n-1] #b=m[0]
        for i in range(1,mid_q):
            if (quantite[i] != 0 and quantite[n-i-1] !=0 ): # cas couple non nul
                b=b*quantite[i]                             # b= n[1]n[2]n[3]m[0]
                prod=prod*(T0/2+sqrt((T0/2)**2+quantite[n-i-1]*quantite[i])) #utilise formule sur njaj=machin en T0
            elif(quantite[i] == 0 and quantite[n-i-1] !=0): # Cas nj nul seulement
                b=b/quantite[n-i-1]                         #b=m[0]n[k]n[l]/m[j] si nj=0 ,nk*nl !=0
                prod=prod/T0
            elif(quantite[i]!=0 and quantite[n-i-1]==0):   # Cas mj nul seulement
                b=b*quantite[i]                            # b est inchangé
                prod=prod*(-T0)
            #print(prod)
        return(prod-b)
    return(L)

def find_sol_exact_3(quantite_,return_X=False):
    """retourne la valeur exacte du minimum pour 3 classifieurs selon une table de quantite donne via quantity_err
    return_X permet de renvoyer les Xj si est à True et renvoie beta_j sinon """
    n=len(quantite_)
    A=[0,0,0,0]
    beta=[0,0,0]
    X=[0,0,0,0]
    quantite=tableau_reorga_3(quantite_)
    L=Make_L(quantite)
    # Find a et b tq L(a)*L(b)<0
    a=1
    b=2
    while(L(a)*L(b)>0):
        a-=100
        b+=100
    # Trouvons T0 via dichotomie
    T0=dichotomie_1D(L,a,b)[0]
    # print("T0:")
    # print(T0)
    # Calule des X0,X1,X2,X3:
    A[0]=(-T0/2+sqrt((T0/2)**2+quantite[n-1]*quantite[0]))/quantite[0]
    for i in range(1,len(A)):
        A[i]=(T0/2+sqrt((T0/2)**2+quantite[n-i-1]*quantite[i]))/quantite[i]
    # On calcule les Xj via les a_j car a_j=exp(X_j)
    # print("A :")
    # print(A)
    X=np.log(A)  # on met un moins car dans le cours la resolutions avec les nj à était faite pour mes -Xj or on veut les Xj
    # print("X:")
    # print(X)
    beta[2]=(X[2]+X[3])/2 # on interverti les roles de b_0 et b_2 car X[1] est en faite X[3] et inversement
    beta[1]=(X[1]+X[3])/2
    beta[0]=(X[1]+X[2])/2
    if(return_X):  
        tmp=X[1]
        X[1]=X[3]
        X[3]=tmp
        return(X[1:]) # retourne seulement X1 X2 X3
    return(beta)

#########################################################
############## SOLUTION EXACT LOGIT ####################
#########################################################

def Make_L_logit(quantite):
    """INPUT: quantite organisé n_0,n_m,nm-1,...,n_1,m_1,m_2,....,m_m,m_0
                                cas 3 classifieurs [n0,n3,n2,n1,m1,m2,m3,m0]"""
    n=len(quantite)
    mid=int(n/2)
    def L(T0):
        prodm0=(quantite[n-1]+T0) #(m0+T)
        prodn0=(quantite[0]-T0)   #(n0-T)
        for i in range(1,mid):
            prodn0=prodn0*(quantite[n-i-1]-T0) #(m1-T)(m2-T)(m3-T)(n0-T)
            prodm0=prodm0*(quantite[i]+T0)     #(n1+T)(n2+T)(n3+T)(m0+T)
        return(prodm0-prodn0)                  #(n1+T)(n2+T)(n3+T)(m0+T)-(m1-T)(m2-T)(m3-T)(n0-T)
    return(L)
##### Fonction trouve el famoso T0

def Trouve_T0_logit(quantite):
    """
        INPUT: quantite organisé [n0,n3,n2,n1,m1,m2,m3,m0]"""
    L=Make_L_logit(quantite)
    # Find a et b tq L(a)*L(b)<0
    a=1
    b=2
    while(L(a)*L(b)>0):     # si L n'a pas de racine dans [a,b] on augmente les bornes jusqu'a trouver celui qui la contient
        a-=100
        b+=100
        # print("a: "+str(a))
        # print("b:"+str(b))
    # Trouvons T0 via dichotomie
    T0=dichotomie_1D(L,a,b)[0]
    print("T0 :"+str(T0))
    return(T0)

def sol_exact_logit_3(quantite_,return_X=False):
    """prend en entrée les quantité non réorganisé et renvoie le beta optimale pour la fonction logit avec 3 classifieurs"""
    n=len(quantite_)
    mid=int(n/2)
    A=[0,0,0,0]
    X=[0,0,0,0]
    beta=[0,0,0]
    quantite=tableau_reorga_3(quantite_)  # quantite =[n0,n3,n2,n1,m1,m2,m3,m0] (cas 3 classifieurs)
    T0=Trouve_T0_logit(quantite)
    #calcul des exp(X_j)=Aj
    A[0]=(quantite[n-1]+T0)/(quantite[0]-T0) # a0=(m0+T0)/(n0-T0)
    for i in range(1,len(A)):
        A[i]=(quantite[mid-1+i]-T0)/(quantite[mid-i]+T0) #aj =(mj-T0)/(nj+T0)
    #calcul des Xj (on regarde si on peut passer au log car on connait pas le signe de m-T0/n+T0 a priori suspicion de tt le temps positif)
    try:
        X=np.log(A)
        # print("X[0] : "+str(X[0]))
    except:
        print("L'un des Aj est nul ou negatif :")
        print(A)
        return(False)
    beta[0]=(X[2]+X[3])/2 
    beta[1]=(X[1]+X[3])/2
    beta[2]=(X[1]+X[2])/2
    if(return_X):   
        return(X[1:]) # retourne seulement X1 X2 X3
    return(beta)

########################################################################
############ FONCTION TRACAGE R2 AVEC BRONE MIN DE SOL EXACTE ##########
########################################################################

def Relaxation1D_exp_tab(jeu_donnee,Classifieur,epsi=10**(-6)):
    # on initialise la fonction de convexification avec exp(-x)
    def phi(x):
        return(exp(-x))
    def dphi(x):
        return(-exp(-x))
    def ddphi(x):
        return(exp(-x))
    # On calcule la solution exacte.
    quantite=quantity_err(Classifieur,jeu_donnee)
    sol_exact=find_sol_exact_3(quantite)

    return()


#######################################################################
###### Permet de passer des X au beta ################################
#######################################################################
def X_to_beta(X):
    beta=[0,0,0]
    beta[0]=(X[1]+X[2])/2 
    beta[1]=(X[0]+X[2])/2
    beta[2]=(X[0]+X[1])/2
    return(beta)





#########################################################################
##################################### ADABOOST ##########################
#########################################################################

def ADABOOST(jeu_donnee,L_classifieur,M=None):
    """description
        INPUT:
                jeu_donnee
                L_classifieur:liste de classifieurs
                M: entier (nombre d'ietration dans l'algorithme)
        
        OUTPUT:
                vecteur de poid pour combinaison des classifieurs minimisant la fonction risque
    """
    
    n=len(jeu_donnee)    # nombre de points
    m=len(L_classifieur) # nombre de classsifieurs
    dim=len(jeu_donnee[0])-1  # dimension R^dim de travaille (pour l'instant R^2)

    x=jeu_donnee[:,:dim]
    etiquette=jeu_donnee[:,dim]

    if(M==None):
        M=m

    #initialisation
    poids=np.ones(n)/n               #w_i^(0)
    alpha_m=np.zeros(M)              #\alpha_m
    indice_m=np.zeros(M)
    e_m=0                            #\epsilon_m

    for i in range(M):
        outil=F_cout_Ada(L_classifieur,jeu_donnee,poids)         # stock le cout pondéré et le resultat de bonne mauvaise classsification
        Liste_cout_min=outil[0]                                                # couts du classsifieurs minimisant le cout pondéré à l'étape i
        res_class_min=outil[1]                                                # resultat des bonnes (0) et mauvaise classification (1) du classifieur minimisant le cout pondéré
        res_mod=(1-2*res_class_min)
        indice_m[i]=int(outil[2])
        e_m=Liste_cout_min/np.sum(poids)
        alpha_m[i]=log((1-e_m)/e_m)/2
        poids=poids*np.exp(-alpha_m[i]*res_mod)                       #mise a jour des poids en fonction des mauvaise classification du classifieur minimisant le cout pondéré
        poids=poids/np.sum(poids)                                 # normalisation des poids  pour obtenir une distribution

    return(alpha_m,indice_m)

def F_cout_Ada(L_classifieur,jeu_donnee,poids):
    """"
        INPUT :
                L_classifieur : liste de classifieurs faibles
                jeu_donnee    : jeu de donnée sous la forme [[x1,etiquette],[x2, etiquette],....]
                poids         : poids donnée pour chaque point du jeu de donnée
        OUTPUT :
                cout_min,res_class_min              si Relax=False    
        """

    n=len(jeu_donnee)         # nombre de points
    dim=len(jeu_donnee[0])-1  # dimension R^dim de travaille (pour l'instant R^2)
    m=len(L_classifieur)      # nombre de classsifieurs

    # separation etiquette et point du jeu de donnée
    x=jeu_donnee[:,:dim]
    etiquette=jeu_donnee[:,dim]
    indice_min=0
    res_classification=np.zeros([m,n])
    Liste_cout=np.zeros(m)
    for j in range(m):
        res_classification[j]=(1-etiquette*L_classifieur[j](x))/2    # 1 si le point est mal classé et 0 sinon (par le classifieur j)
        Liste_cout[j]=np.sum(res_classification[j]*poids)                        # on somme les mauvaise classsification pondéré par les poids pour chaque point

        if(Liste_cout[j]<Liste_cout[indice_min]):                 
            indice_min=j                                          # on recupere dans indice_min l'indice du classifieur minimisant le cout pondéré        

    return(Liste_cout[indice_min],res_classification[indice_min],indice_min)    # on renvoie le cout pondéré et l'ensemble des (0/1) pour l'indice minimisant le cout pondéré



def RELAXATION_BOOST(jeu_donnee,L_classifieur,M):
    n=len(jeu_donnee)    # nombre de points
    m=len(L_classifieur) # nombre de classsifieurs
    dim=len(jeu_donnee[0])-1  # dimension R^dim de travaille (pour l'instant R^2)

    x=jeu_donnee[:,:dim]
    etiquette=jeu_donnee[:,dim]

    #initialisation
    poids=np.ones(n)/n                   #w_i^(0)
    alpha_m=np.zeros([M,m])              #\alpha_m
    e_m=0                                #\epsilon_m

    for k in range(M):
        for i in range(m):
            pred=L_classifieur[i](x)                   # classification hypothetique du classifieur i (-1 ou 1 en fonciton de la prediction)
            res_class=(1-etiquette*pred)/2                         # contient 1 pour les points mal classé et 0 pour ceux bien classé
            e_m=np.sum(res_class*poids)/np.sum(poids)
            alpha_m[k,i]=log((1-e_m)/e_m)/2                                #calcul alpha pour le i-eme classifieur à l'iteration k
            poids=poids*np.exp(-alpha_m[k,i]*(pred*etiquette))                   #mise à jour des poids
            poids=poids/np.sum(poids)                                    # normalisation des poids pour obtenir une distribution
            
    return(alpha_m)


# ADAPTATION DE L'ALGO ADABOOST SUR LA FONCTION logit(x)= log(1+exp(-x))


def ADALOGIT(jeu_donnee,L_classifieur,M=None):
    """Descritpion
                INPUT:
                jeu_donnee      : jeu de donnée
                L_classifieur   : Liste des classifieurs faiblent
                M               : Nombre d'iteration 
                OUTPUT:
    """
    n=len(jeu_donnee)    # nombre de points
    m=len(L_classifieur) # nombre de classsifieurs
    dim=len(jeu_donnee[0])-1  # dimension R^dim de travaille (pour l'instant R^2)

    x=jeu_donnee[:,:dim]
    etiquette=jeu_donnee[:,dim]

    if(M==None):
        M=m

    #initialisation
    poids=np.ones(n)/n               #w_i^(0)
    z=np.zeros(M)
    alpha_m=np.zeros(M)              #\alpha_m
    indice_m=np.zeros(M)
    e_m=0                            #\epsilon_m

    for i in range(M):
        outil=F_cout_Adalogit(L_classifieur,jeu_donnee,poids)         # stock le cout pondéré et le resultat de bonne mauvaise classsification
        Liste_cout_min=outil[0]                                                # couts du classsifieurs minimisant le cout pondéré à l'étape i
        res_class_min=outil[1]                                                # resultat des bonnes (0) et mauvaise classification (1) du classifieur minimisant le cout pondéré
        res_mod=(1-2*res_class_min)
        indice_m[i]=int(outil[2])
        e_m=Liste_cout_min/np.sum(poids)
        alpha_m[i]=log((1-e_m)/e_m)/2
        poids=poids*np.exp(-alpha_m[i]*res_mod)                       #mise a jour des poids en fonction des mauvaise classification du classifieur minimisant le cout pondéré
        poids=poids/np.sum(poids)                                 # normalisation des poids  pour obtenir une distribution

    return(alpha_m,indice_m)

def F_cout_Adalogit(L_classifieur,jeu_donnee,poids):
    """"
        INPUT :
                L_classifieur : liste de classifieurs faibles
                jeu_donnee    : jeu de donnée sous la forme [[x1,etiquette],[x2, etiquette],....]
                poids         : poids donnée pour chaque point du jeu de donnée
        OUTPUT :
                cout_min,res_class_min              si Relax=False    
        """

    n=len(jeu_donnee)         # nombre de points
    dim=len(jeu_donnee[0])-1  # dimension R^dim de travaille (pour l'instant R^2)
    m=len(L_classifieur)      # nombre de classsifieurs

    # separation etiquette et point du jeu de donnée
    x=jeu_donnee[:,:dim]
    etiquette=jeu_donnee[:,dim]
    indice_min=0
    res_classification=np.zeros([m,n])
    Liste_cout=np.zeros(m)
    for j in range(m):
        res_classification[j]=(1-etiquette*L_classifieur[j](x))/2    # 1 si le point est mal classé et 0 sinon (par le classifieur j)
        Liste_cout[j]=np.sum(res_classification[j]*poids)                        # on somme les mauvaise classsification pondéré par les poids pour chaque point

        if(Liste_cout[j]<Liste_cout[indice_min]):                 
            indice_min=j                                          # on recupere dans indice_min l'indice du classifieur minimisant le cout pondéré        

    return(Liste_cout[indice_min],res_classification[indice_min],indice_min)    # on renvoie le cout pondéré et l'ensemble des (0/1) pour l'indice minimisant le cout pondéré




###################################################################"
######### AXE DE RECHERCHE SUR ARBRE DE BOOSTING ##################
###################################################################


def Tree_boost_exp(Nb_class,Nb_level,jeu_donnee):
    """Description
                    INPUT:
                            Nb_class: Nombre de classifieur faiblent qui seront les feuilles de l'arbre (le depart)
                            Nb_level: Nombre de fois où l'on procede à un regroupement de Nb_class**(1/Nb_level) classifieur en un via boosting
                            jeu_donnee: jeu de donnée
                    OUTPUT:
                        Classifieur resultant d'un arbre à Nb_level et à Nb_class feuille.


        PS: il faut que Nb_class**(1/Nb_level) soit un entier naturel pour que l'algorithme fonctionne
    """
    fClassifieur=Make_good_classifieur_medRn(Nb_class,jeu_donnee)[0]


###############################################################
################### AFFICHAGE REGION DE CLASSIFICATION ########
###############################################################


def Plot_region_Classifieur(H,box,Nmax,jeu_donnee):
    """Description
                    INPUT:
                        H: classifieur dont on veut voir les regions de décision
                        box: la region de R**2 que l'on veut voir classifier
                        Nmax: nombre de point tiré au hasard dans la region pour etre classifié
                        jeu_donnee: jeu de donnée
                    OUTPUT:
                        Plot la region de classfication du classifieur H dans la region délimité par box.
    """
    # tirage des Nmax points aléatoire dans le pavé box
    xrang=np.random.uniform(box[0][0],box[0][1],Nmax)
    yrang=np.random.uniform(box[1][0],box[1][1],Nmax)
    # on met les points dans une liste pour créer un jeu de donneé
    point=np.array([xrang,yrang,]).T
    
    #Calcul du taux de réussite du classifieur H pour le jeu de donnée
    tx_reussite=np.sum((H(jeu_donnee[:,:2])*jeu_donnee[:,2]+1)/2)/len(jeu_donnee)
    res=H(point)
    # Trie pour avoir les points de classA avant les points de classB
    nb_class1=int(np.sum(1-res)/2)
    x_tri=xrang[np.argsort(res)]
    y_tri=yrang[np.argsort(res)]
    
    
    #Affichage de la region de classification
    fig = plt.figure(1,facecolor=(1, 1, 1))
    plt.clf()
    plt.scatter(x_tri[:nb_class1],y_tri[:nb_class1],s=4,label="ClassB")
    plt.scatter(x_tri[nb_class1:],y_tri[nb_class1:],s=4,label="ClassA")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("tx reussite : "+str(round(100*tx_reussite,2))+"%")