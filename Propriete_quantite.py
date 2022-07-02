import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from math import log

from relaxation_nclassifieur import Make_classifieur_faible_med_Rn,quantity_err,Classifieur_ab_to_vec_foncRn,Make_table_verite,Relaxation_exact_exp_beta_q



####################################################################
###### QUANTITE ALEATOIRE SUIVANT UNE ERREUR CONNNUE
def rand_quantite(M):
	quantite=np.random.random(2**M)
	quantite=quantite/np.sum(quantite) # pour travailler avec des quantites dans [0,1] normalisé
	return(quantite)

def rand_quantite_diff(M):
	quantite=np.random.random(2**M)*2-1     # nombre aleatoire sur [-1,1]
	quantite=quantite/np.sum(abs(quantite)) # pour travailler avec des quantites dans [0,1] normalisé
	return(quantite)
##############################################

def Make_labels(m):
    """Description
		    INPUT : 
			    m: Nombre de classifieurs
		    OUTPUT :
			    Liste des états possibles (sous format string)
    """
    form='0'+str(m)+'b'
    return([format(x,form) for x in range(2**m)])


def Plot_moyenne_distrib(m,jeu_donnee,Nmax,plot=True,pp=False):
    """Description
                    INPUT:
                            m         : Nombre de classifieur
                            jeu_donnee: jeu de donnée
                            Nmax      : nombre de test effectué pour obtenir une moyenne de la distribution des quantités
                            plot=True : Affiche la moyenne pour cahque configuration sur un graphique
                            pp=False  : Enregistre dans un fichier si pp est un pdf open
                    OUTPUT:
                        distribm: redonne les moyennes du nombre de points dans chaque configuration pour m classifieurs

    """
    quanttm=0
    for i in range(Nmax):
        Class=Make_classifieur_faible_med_Rn(m,jeu_donnee)
        L=Classifieur_ab_to_vec_foncRn(Class)
        quanttm+=quantity_err(L,jeu_donnee)
    distribm=quanttm/Nmax
    if(plot==True):
        plt.figure()
        plt.clf()
        plt.plot(distribm/distribm[len(distribm)-1])
        plt.yscale("log")
        plt.xticks(np.arange(2**m),Make_labels(m), rotation='vertical')
        plt.title("Cas "+str(m)+" Classifieurs")
        if(pp):
            pp.savefig(dpi=1500,bbox_inches="tight")
        plt.show()
    return(distribm)

def Plot_distrib_hue_partition(m,jeu_donnee,Nmax,plot=True,pp=False):
	"""Description
			INPUT:
				m : Nombre de Classifieur
				jeu_donnee : jeu donnee
				Nmax : nombre de tirage de vecteur aléatoire suivant la distribution des quantités selon la partition
				plot : Renvoie le grpahique des distribution si True
			OUTPUT:
				Graphique des distribution si plot == True
				quant_tabm.T : tableau de vecteur aléatoire suivant une loi inconnue reposant sur le jue de donnee
	"""
	# CREATION DU TABLEAU DE QUANTITES POUR NMAX TIRAGE
	taille=len(jeu_donnee)
	quant_tabm=np.zeros([Nmax,2**m])
	for i in range(Nmax):
		Class=Make_classifieur_faible_med_Rn(m,jeu_donnee)
		L=Classifieur_ab_to_vec_foncRn(Class)
		quant=quantity_err(L,jeu_donnee)
		quant_tabm[i,:]=quant/taille  # divison pour travailler sur [0,1]	
	
	#PLOT
	if(plot==True):
		titre=Make_labels(m)
		for i in range(2**m):
			sns.displot(quant_tabm.T[i],kind="kde")
			plt.title("Distribution pour l'état : "+titre[i])
			plt.ylabel("%")
			plt.xlabel("Quantité verifiant "+titre[i])
			if(pp):
				pp.savefig(dpi=1500,bbox_inches="tight")
			plt.show()
	return(quant_tabm.T)

def Plot_all_distrib_in_same_graph(Tableau,m,pp=False):
	"""
		INPUT :
			Tableau : Output de la fonction Plot_distrib_hue_partition(m,jeu_donnee,Nmax,plot=True)
			m       : Nombre de Classifieurs
		Output :
			Graphique de toutes les distributions superposées
	"""
	titre=Make_labels(m)
	data_df = pd.DataFrame(Tableau.T, columns=titre)
	plt.figure()
	plt.clf()
	sns.displot(data=data_df, kind="kde")
	plt.title("Distribution du nombre de points verifiants chaque config")
	if(pp):
		pp.savefig(dpi=1500,bbox_inches="tight")  # SI on veut enregistrer les resultats dans un pdf
	plt.show()


def Plot_distrib_hue_config_nb_True(m,jeu_donnee,Nmax,plot=True):
	"""Description
			INPUT:
				m : Nombre de Classifieur
				jeu_donnee : jeu donnee
				Nmax : nombre de tirage de vecteur aléatoire suivant la distribution des quantités selon la partition
				plot : Renvoie le grpahique des distribution si True
			OUTPUT:
				Graphique des distribution selon le nombre de classifieurs disant vrai si plot == True
				quant_tabm.T : tableau de vecteur aléatoire suivant une loi inconnue reposant sur le jue de donnee

	"""

	# CREATION DU TABLEAU DE QUANTITES POUR NMAX TIRAGE
	taille=len(jeu_donnee)
	quant_tabm=np.zeros([Nmax,2**m])
	for i in range(Nmax):
		Class=Make_classifieur_faible_med_Rn(m,jeu_donnee)
		L=Classifieur_ab_to_vec_foncRn(Class)
		quant=quantity_err(L,jeu_donnee)
		quant_tabm[i,:]=quant/taille  # divison pour travailler sur [0,1]	
	
	#PLOT
	if(plot==True):
		titre=Make_labels(m)
		for i in range(2**m):
			sns.displot(quant_tabm.T[i],kind="kde")
			plt.title("Distribution pour l'état : "+titre[i])
			plt.ylabel("%")
			plt.xlabel("Quantité verifiant "+titre[i])
			plt.show()
	return(quant_tabm.T)


def Comptage_pn_pp_pd(quantite):
	"""Description
			INPUT:
				quantite
			OUTPUT:
				[pp,pd,pn]= [nombre de pair pleine, nombre de paire Triviale, nombre de pair nulle] 
	"""
	
	pn=0  # nombre de pair avec 2 0
	pp=0  # nombre de pair pleine
	pd=0  # nombre de pair avec un unique 0
	taille=len(quantite)
	mid=int(taille/2)
	for i in range(mid):
		if(quantite[i]*quantite[taille-i-1] !=0):
			pp+=1
		elif(quantite[i] + quantite[taille-i-1] ==0):
			pn+=1
		else:
			pd+=1
	return(np.array([pp,pd,pn]))

def Histogramme_quantite(Nmax,M,jeu_donnee,fichier_sav=None):
	"""Description
		    INPUT:
			    Nmax: nombre de tirage de classsifieurs faibles
			    M   : nombre de classifieur mis en jeu
			    jeu_donnee : jeu de donnee
			    fichier_sav : mettre sous str le nom+extension si l'on veut enregistrer la figure
		    OUTPUT:
			    show histogramme des quantités en fonction du nombre de classifieurs vrai
			    Si fichier_sav, enregistre la figure sous le nom donnée
	"""
	tab=Make_table_verite(M,True)
	nb1=np.sum((tab+1)/2,axis=1)
	quantite=0
	for i in range(Nmax):
		Class=Make_classifieur_faible_med_Rn(M,jeu_donnee)
		Classf=Classifieur_ab_to_vec_foncRn(Class)
		quantite+=quantity_err(Classf,jeu_donnee)
	quantite=quantite/Nmax
	quant=np.zeros(M+1)
	for i,x in enumerate(nb1):
		quant[int(x)]+=quantite[i]
	import pylab
	width = 0.5
	BarName = map(str,np.arange(0,M+1).tolist())
	pylab.xticks(np.arange(0,M+1),BarName)
	plt.bar(np.arange(0,M+1),quant, width, color='b')
	plt.xlabel("Nombre de Classifieur Vrai")
	plt.ylabel("Nombre de point")
	plt.title("Classifieurs tirés au hasard")
	if(fichier_sav):
		plt.savefig(fichier_sav,dpi=1500,bbox_inches='tight')
	plt.show()



###################################################
########### ETUDE STABILITE MINIMUM ###############
###################################################


def Region_rob(quantite,Nmax,psi,res,erreur):
	"""Description
		INPUT : 
		    quantite : de taille 2**M où M est le nombre de classifieur dans [0,1]**(2**M)
		    Nmax=nombre de quantité alétoire tiré
		OUTPUT:
		    [quantite_rand,...] : quantite_rand est un tableau de quantite randome qui ne change pas le signe des Xj resultant
	"""
	M=int(log(len(quantite))/log(2))
	Tab_ver=Make_table_verite(M)
	x0=[0]*M
	exact=Relaxation_exact_exp_beta_q(quantite,x0,epsi=10**(-6),nmax=30,tab_val=False)
	sign_Xj_ex=np.sign(np.dot(Tab_ver,exact))  #sign Xj de la table exacte
	for i in range(Nmax):
		quant_pert2=np.copy(quantite)+rand_quantite_diff(M)*psi
		x0=[0]*M
		sol=Relaxation_exact_exp_beta_q(quant_pert2,x0,epsi=10**(-6),nmax=30,tab_val=False)
		if(np.all(np.sign(np.dot(Tab_ver,sol))==sign_Xj_ex)):
			res.append(quant_pert2)
		else:
			erreur.append(quant_pert2)
	return([res,erreur])

def Region_robustesse_quantite(quantite,Nmax,epsi,ax1,ax2,res=[],err=[],rajout=False,fichier_sav=None):
	"""Description
			INPUT:
				quantite:    vecteur quantité
				Nmax:	Nombre max de tirage pour chaque qtite avec une erreur donnée
				epsi:	
				ax1,ax2: Axes de projection de la region de robustesse du vecteur quantite (commence à 0)
				res,err:
				rajout: si on veut rajouter des points à res,err -> True si on veut repartir de 0 -> False
				fichier_sav: mettre nom du fichier avec extension en str si on veut l'enregistrer, ex: fichier_sav="plot_region_conf.pdf"

			OUTPUT:
				cette fonction permet d'afficher la region projetée sur 2 coordonnées du vecteur quantité où le signe du classifieur résultant est inchangé.

	NB: faire attention au vecteur quantité mis e entrée ainsi que la borne d'erreur voulu car il peut y avoir des pb d'existence et d'unicité du minimum (apparition de 0)
	"""
	if(rajout):
		res,err=Region_rob(quantite,Nmax,epsi,res,err)
	plt.scatter(np.array(res)[:,ax1],np.array(res)[:,ax2],s=3,color='y')
	#plt.scatter(np.array(err)[:,ax1],np.array(err)[:,ax2],s=4,color='k')
	plt.scatter(quantite[ax1],quantite[ax2])
	plt.title("Region de Robustesse")
	plt.xlabel("coordonnée "+str(ax1))
	plt.ylabel("coordonnée "+str(ax2))
	plt.axis('equal')
	if(fichier_sav):
		plt.savefig(fichier_sav,dpi=1500,bbox_inches='tight')
	plt.show()
	return([res,err])



def plot_errbeta_errquantite(quantite,epsiMin,epsiMax,pas,fichier_sav=None):
    """Description
                    INPUT:
                            quantite:             tableau des quantités pour M classifieurs
                            epsiMin,epsiMax,pas:  tableau de marge d'erreur en norme sur les quantités voulu
                            fichier_sav:          doit comporter le nom du fichier+extension en str pour enregistrer la figure 
                    OUTPUT:
                            erreur_sol:

    """
    M=int(log(len(quantite))/log(2))
    x0=[0]*M
    exact=Relaxation_exact_exp_beta_q(quantite,x0,epsi=10**(-6),nmax=30,tab_val=False)
    precision=np.arange(epsiMin,epsiMax,pas)
    erreur_sol=[]
    for psi in precision :
        quant_pert2=np.copy(quantite)+rand_quantite(M)*psi
        x0=[0]*M
        sol=Relaxation_exact_exp_beta_q(quant_pert2,x0,epsi=10**(-6),nmax=30,tab_val=False)
        erreur_sol.append(np.linalg.norm(np.array(exact)-np.array(sol)))
    
    plt.scatter(precision,erreur_sol,label="simulation")
    plt.plot(precision,M*precision,"k-",label=r"x->$M$x")
    plt.title(r" $||\beta_{exact}-\beta_{pert}||_2$ en fonction de $||q_{exact}-q_{pert}||_2 $"+u"\n Cas M="+str(M))
    plt.legend()
    plt.ylabel(r"$||\beta_{exact}-\beta_{pert}||_2$")
    plt.xlabel(r"$||q_{exact}-q_{pert}||_2 $")
    if(fichier_sav):
        plt.savefig(fichier_sav,dpi=1500,bbox_inches='tight')
    plt.show()
    return(erreur_sol)

def Conv_err_emp(quantite,errMin,errMax,pas,Nb_test):
	"""Descrition
		    INPUT: 
			    quantite, 
			    errMin,errMax,pas : pour donner la discretisation des erreurs de precision sur quantite qui vont permettre
						de creer une autre quantité2 dont la norme de la difference entre les deux quantitées va etre
						un élément du tableau np.arange(errMin,errMax,pas)
			    Nb_test : nombre de qauntite testé pour une erreur donnée (afin de faire une moyenne)
		    OUTPUT:
	"""
	#Erreur=np.log(np.arange(1,1+9*10**(-1),5*10**(-2)))
	Erreur=np.arange(errMin,errMax,pas)
	M=int(log(len(quantite))/log(2))
	Tab_ver=Make_table_verite(M)
	x0=[0]*M
	exact=Relaxation_exact_exp_beta_q(quantite,x0,epsi=10**(-6),nmax=30,tab_val=False)
	sign_Xj_ex=np.sign(np.dot(Tab_ver,exact))  #sign Xj de la table exacte
	stock=[]
	for psi in Erreur:
		nb_signe_diff=0
		for i in range(Nb_test):
			quant_pert2=np.copy(quantite)+rand_quantite_diff(M)*psi
			x0=[0]*M
			sol=Relaxation_exact_exp_beta_q(quant_pert2,x0,epsi=10**(-6),nmax=30,tab_val=False)
			nb_signe_diff+=np.count_nonzero(np.sign(np.dot(Tab_ver,sol))==sign_Xj_ex)
		stock.append(nb_signe_diff/Nb_test)
	return(stock)



def Convergence_signXj_boost(quantite,fichier_sav=None):
    """Description
        INPUT:
                quantite:   vecteur quantite à étudier
                fichier_sav: y mettre le nom du fichier où l'on veut sauvegarder l'image du graphique obtenu (ne rien mettre si on veut pas enregistrer)
        OUTPUT:
                Graphique de l'évolution des signes des Xj selon le nombre d'iteration dans l'algorithme de relaxation
    """
    M=int(log(len(quantite))/log(2))
    Tab_ver=Make_table_verite(M,False)
    x0=[0]*M
    tab_val=Relaxation_exact_exp_beta_q(quantite,x0,epsi=10**(-6),nmax=100,tab_val=True)
    Nb_ite=tab_val[2]
    erreur=tab_val[1][:Nb_ite]
    tab_beta=tab_val[0][:Nb_ite]
    
    Tab_Xj=np.zeros([Nb_ite,2**(M-1)])
    for i,beta in enumerate(tab_beta):
        Tab_Xj[i,:]=np.dot(Tab_ver,beta)
    
    Tab_sign_Xj=np.sign(Tab_Xj)
    for i in range(len(Tab_Xj)):
        plt.scatter(np.arange(0,len(Tab_sign_Xj[0])),i*Tab_sign_Xj[i],color='k',s=1)
    #plt.yticks(np.arange(0,len(Tab_sign_Xj))[::4],erreur[:len(Tab_sign_Xj)][::4])
    plt.xlabel(r"$X_j$")
    plt.ylabel("precision")
    plt.title(r"Signe des $X_j^{(k)}$ dans l'algo relaxation")
    
    ylabel=[]
    for err in (erreur[:len(Tab_sign_Xj)][::6]):
        ylabel.append(format(err,'.0E'))
    import pylab
    plt.yticks(np.arange(0,len(Tab_sign_Xj))[::6],ylabel)
    if(fichier_sav):
        plt.savefig(fichier_sav,dpi=1500,bbox_inches='tight')
    plt.show()
    
    return(Tab_Xj,tab_val[1])







def save_plot_jeu(jeu_donnee,taille,Classifieur,pp):
    x0=-10
    x1=10
    plt.figure()
    plt.clf()

    plt.scatter(jeu_donnee[:,0][:taille],jeu_donnee[:,1][:taille],label="Clust +1")
    plt.scatter(jeu_donnee[:,0][taille:],jeu_donnee[:,1][taille:],label="Clust -1")
    i=0

    for x in Classifieur:
        plt.plot([x0,x1],[(-x0*x[0][0]+x[1])/x[0][1],(-x1*x[0][0]+x[1])/x[0][1]],label="Classifieur n°"+str(i))
        i+=1
    plt.legend()
    plt.title("Jeu de donnee et Classifieurs etudiés")
    plt.xlim([-10,10])
    plt.ylim([-5,16])
    pp.savefig()


def function_scatters(quant,table,title,pp):
    plt.figure()
    plt.clf()

    plt.scatter(quant[0],quant[1],c='k',s=3,label="Meme config")
    plt.scatter(table[0],table[1],marker="+",c='y',s=3,label="Meme table quantité")
    plt.title(title)
    plt.legend()
    plt.xlabel("a", fontsize = 13)
    plt.ylabel("b", fontsize = 13)
    pp.savefig()


