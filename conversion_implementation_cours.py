from numpy import copy

from print import Tab_verite_reorga





def switch_value(tableau,i,j):
	"""description
		INPUT:
			tableau d'element np.darray
			i : indice du tableau
			j : indice du tableau !=j
	  	OUTPUT:
	   		tableau_switch ou les valeurs en i et j on était permutté"""
	temp=tableau[i]
	tableau[i]=tableau[j]
	tableau[j]=temp
	return(tableau)



def reorganisation(quantite,Table_verite):
	"""explication
		INPUT:
			quantite :
				taille : [1,2**nb_class]
				forme : cas 3 classifieurs [n0,n3,n2,m1,n1,m2,m3,m0]
			Table_verite :
				taille : [2**nb_class,nb_class]
				forme : cas 3 classifieurs
					 G1  G2  G3
					[[-1 -1 -1],   -X0 -> n0
					 [-1 -1  1],   -X3 -> n3
					 [-1  1 -1],   -X2 -> n2
					 [-1  1  1],    X1 -> m1 
					 [ 1 -1 -1],   -X1 -> n1
					 [ 1 -1  1],    X2 -> m2
					 [ 1  1 -1],    X3 -> m3
					 [ 1  1  1]]    X0 -> m0
			
		OUTPUT:
			quantite_orga :
				taille : [1,2**nb_class]
				forme : cas 3 classifieurs [n0,n3,n2,n1,m1,m2,m3,m0]
			Table_verite_orga :
				taille : [2**nb_class,nb_class]
				forme : cas 3 classifieurs
					 G1  G2  G3
					[[-1 -1 -1],   -X0 -> n0
					 [-1 -1  1],   -X3 -> n3
					 [-1  1 -1],   -X2 -> n2
					 [ 1 -1 -1],   -X1 -> n1
					 [-1  1  1],    X1 -> m1
					 [ 1 -1  1],    X2 -> m2
					 [ 1  1 -1],    X3 -> m3
					 [ 1  1  1]]    X0 -> m0
			DESCRIPTION : on a échangé les deux élements du milieu qui correspondent à (-X1,X1) et (n1,m1)
				      pour retourner des tableaux avec d'abord les n_j ainsi que les m_j
		"""
	mid=int(len(quantite)/2)
	quantite_orga=copy(quantite)
	temp=quantite_orga[mid-1]
	quantite_orga[mid-1]=quantite_orga[mid]
	quantite_orga[mid] =temp
	Table_verite_orga=copy(Table_verite)

	return([quantite_orga,Table_verite_orga])


def appairage(quantite,Table_verite):
	"""description
		INPUT: quantite reorganisé (passé par la fonction reorganisation())
			forme : cas 3 classifieurs [n0,n3,n2,n1,m1,m2,m3,m0]
		OUTPUT:"""
	quantite_app=[]
	Tab_verite_app=[]
	return([quantite_app,Tab_verite_app])


def reorga_et_appairage(quantite,Table_verite):
	"""description
		INPUT:
		OUTPUT:""" 