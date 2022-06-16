from matplotlib.backends.backend_pdf import PdfPages

from relaxation_nclassifieur import *

def func(Classifieur,jeu_donnee,indice,Nmax,spars,quant=[[],[]],tabv=[[],[]]):
    """
        INPUT:
                Classifieur : liste des classifieurs sous la forme [[vec,d],...] , (m Classifieurs)
                jeu_donnee  :  Jeu de donnée
                indice : indice du classifieur dont on veut voir sa robustesse entre [|0,m-1|]
                Nmax : nombre de points qu'on va tirer au hasard
                spars : distance sur les axes où l'on va tirer les points
            OPTIONELLE:
                [a_quant  b_quant] : tableau où seront stockés les points (a,b) qui ne change pas la table de quantite
                [a_tab_v  b_tab_v] : tableau où seront stockés les points (a,b) qui ne change pas la table de configuration
                
        OUTPUT:
                [[a_quant,b_quant],[a_tabv,b_tab_v]]
    """
    res=Classifieur[indice]/Classifieur[indice][0][1]
    a=res[0][0]
    b=res[1]
    alim=[a-spars,a+spars]
    blim=[b-spars,b+spars]
    Classifieurf=Classifieur_ab_to_vec_foncRn(Classifieur)                     # transforme en liste fonction
    table_0_1_init,quant_init=quantity_config_et_quant(Classifieurf,jeu_donnee)# clacul de quant et table_config voulu
    
    Class_rec=np.copy(Classifieurf)
    
    for i in range(Nmax):
        # CREATION DU CLASSIFIEUR ALEATOIRE PROCHE DE L'INITIALE
        a_rand=rd.uniform(alim[0],alim[1])
        b_rand=rd.uniform(blim[0],blim[1])

        Class=[np.array([a_rand,1]),b_rand]
        Class_rec[indice]=Classifieur_ab_to_vec_foncRn([Class,])[0]   # on remplace le indice-eme classifieur par celui tiré au hasard
        table_0_1_rand,quant_rand=quantity_config_et_quant(Class_rec,jeu_donnee)
        if(np.all(table_0_1_rand==table_0_1_init)):
            tabv[0].append(a_rand)
            tabv[1].append(b_rand)            
        elif(np.all(quant_rand==quant_init)):
            quant[0].append(a_rand)
            quant[1].append(b_rand)
    return([quant,tabv])

####################################################
####### SAUVEGARDER LES GRAPHES SUR LE MEME PDF ####
####################################################


def save_plot_jeu(jeu_donnee,Classifieur,pp):
    """Sauvegarde le graphique du jeu de donnee et des Classifieurs dans pp"""
    x0=-10
    x1=10
    plt.figure()
    plt.clf()

    plt.scatter(jeu_donnee[:,0][:500],jeu_donnee[:,1][:500],label="Clust +1")
    plt.scatter(jeu_donnee[:,0][500:],jeu_donnee[:,1][500:],label="Clust -1")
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