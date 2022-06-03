


def find_racine_unique_d3(a,b,c):
	from numpy import cbrt
	"""INPUT : a,b,c pour trouver la racine du polynome T^3+aT^2+bT+c
	   OUTPUT: T0 tel que  T0^3+aT0^2+bT0+c
	   INFO: utilisation des formules de cardan """
	p=b-(a**2)/3
	q=c-a*b/3+2*(a**3)/27
	alpha=cbrt((-q/2+((q**2)/4+(p**3)/27)**(1/2)))
	beta=cbrt((-q/2-((q**2)/4+(p**3)/27)**(1/2)))
	y=alpha+beta
	T=y-a/3
	return(T)



def construction_poly_logit_debile(quantite):
	"""INPUT : quantite sous la forme n0,m_3,m_2,...m_1,n_1,...,n_3,m_0
	   OUTPUT: coefficient du polynome de associé à logit"""
	n0=quantite[0]
	n3=quantite[1]
	n2=quantite[2]
	n1=quantite[3]
	m1=quantite[4]
	m2=quantite[5]
	m3=quantite[6]
	m0=quantite[7]
	div=n0+n1+n2+n3+m3+m2+m1+m0
	coeff2=-(n1*n2+n1*n3+n2*n3+n1*m0+n2*m0+n3*m0)+(m1*m2+m1*m3+m1*n0+m2*m3+m2*n0+m3*n0)
	coeff1=n1*n2*n3+n1*n2*m0+n1*n3*m0+n2*n3*m0+(m1*m2*m3+m1*m2*n0+m1*m3*n0+m2*m3*n0)
	coeff0=-(n1*n2*n3*m0)+m1*m2*m3*n0
	return([coeff2/div,coeff1/div,coeff0/div])

def somme_double_prod(liste):
	somme=0
	n=len(liste)
	for i in range(n-1):
		for j in range(i+1,n):
			somme=somme+liste[i]*liste[j]
	return(somme)


def somme_triple_prod(liste):
	somme=0
	n=len(liste)
	for i in range(n-2):
		for j in range(i+1,n-1):
			for k in range(j+1,n):
				somme=somme+liste[i]*liste[j]*liste[k]