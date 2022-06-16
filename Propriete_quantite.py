import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from relaxation_nclassifieur import Make_classifieur_faible_med_Rn,quantity_err,Classifieur_ab_to_vec_foncRn



def Make_labels(m):
    """Description
    		INPUT : 
    			m: Nombre de classifieurs
    		OUTPUT :
    			Liste des etats possibles (sous format string)
    """
    form='0'+str(m)+'b'
    return([format(x,form) for x in range(2**m)])


def Plot_moyenne_distrib(m,jeu_donnee,Nmax,plot=True,pp=False):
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

def Comptage_pn_pp_pd(quantite):
	"""Description
			INPUT:
				quantite
			OUTPUT:
				[pp,pd,pn]= [nombre de pair pleine, nombre de pair dégénéré, nombre de pair nulle] 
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