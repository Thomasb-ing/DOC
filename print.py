from math import log
import numpy as np

def Make_table_verite(n,entiere=False):
    """creation de la table de verité mais pour les -X_j j in J"""
    form='0'+str(n)+'b'
    table_verite=[list(format(x,form)) for x in range(2**(n-1))]
    # conversion de chaque elements en int
    table_verite=np.array([[-1 if x=='0' else int(x)  for x in value] for value in table_verite])
    if(entiere):
        table_verite=np.concatenate((table_verite,table_verite[::-1]*(-1)),axis=0)
    return(table_verite)

def print_quantity(quantite_):
    n=len(quantite_)
    mid=int(n/2)
    nb_classifieur=int(log(len(quantite_))/log(2))
    Table_verite_=Make_table_verite(nb_classifieur)
    Outil_reorga=Reorganisation(Table_verite_,quantite_)
    Table_verite=Outil_reorga[0]
    quantite=Outil_reorga[1]
    for i in range(mid):
        print("n_"+str(Table_verite[i])+" : "+str(quantite[i]))
        print("m_"+str((-1)*Table_verite[i])+" : "+str(quantite[n-i-1]))

def print_quantity_tree(quantite):
    n=len(quantite)
    mid=int(n/2)
    nb_classifieur=int(log(len(quantite))/log(2))
    Table_verite_non_range=Make_table_verite(nb_classifieur)
    Table_verite=Tab_verite_reorga()
    for i in range(mid):
        print("n_"+str(Table_verite[i])+" : "+str(quantite[i]))
    for j in range(mid):
        print("m_"+str((-1)*Table_verite[mid-j-1])+" : "+str(quantite[mid+j]))

######### TABLEAU DE REORGANISATION POUR 3 classifieurs
def tableau_reorga_3(quantite_):
    """Reorganise le tableau de quantite n0,m_m,....,n1 sous la forme n0,m_m,...,m_2,m_1"""
    quantite=np.copy(quantite_)
    temp=quantite[4]
    quantite[4]=quantite[3]
    quantite[3]=temp
        
    return(quantite)

def Tab_verite_reorga(Tab_verite):
	"""Prend une table de verité decrite à moitié, i.e seulement -X0 et X_end,X_end-1,....,X_2,-X_1
	et renvoie une belle table de -X0,X1,X2,X3,X4.... qui est en accord avec le tableau des quantite reorganisé"""
	n=len(Tab_verite)
	Tab_verite[n-1]=Tab_verite[n-1]*(-1)
	return(Tab_verite)

def Reorganisation(Tab_verite,Quantite):
	"""INPUT: Tab_verite sous la forme -X0,Xm,Xm-1,...,X2,-X1
		  Quantite sous la forme   n0,m_m,m_(m-1),...,m_2,n_1,m_1,n_2,n_3...,m_0
	   OUTPUT:Tab_verite_reo sous la forme -X0,X_m,X_m-1,....,X_2,X_1
	   	   Quantite_reorga sous la forme n0,m_m,m_(m-1),...,m_2,m_1,n_1,n_2,n_3...,m_0"""
	Tab_verite_reo=Tab_verite_reorga(Tab_verite)
	Quantite_reorga=tableau_reorga_3(Quantite)
	return([Tab_verite_reo,Quantite_reorga])
