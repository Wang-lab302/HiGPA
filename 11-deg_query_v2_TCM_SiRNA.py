import pandas as pd
import numpy as np
import scipy.stats as stats
import polars as pl
from scipy.stats import norm
from statsmodels.stats.multitest import fdrcorrection
from cmapPy.pandasGEXpress.parse import parse
import argparse
import os
import sys
from datetime import datetime


def MWUtest(query,dataset,direction):

    genes = query.loc[query["direction"] == direction,"deg"].values.tolist()
    genes = np.intersect1d(genes, dataset.index)

    df_direction = df[df['deg'].isin(genes)]
    query_exprs = dataset.loc[genes]

    U1, p_value = stats.mannwhitneyu(query_exprs, dataset.drop(genes), nan_policy='omit')
    
    n1 = dataset.loc[query['deg'][query['direction'] == direction]].count()
    n2 = dataset.count()- n1

    U2 = n1*n2 - U1

    U = pd.DataFrame({'U1':U1,'U2':U2}).min(axis=1)
    z_score = (U - n1*n2/2 + 0.5)/np.sqrt(n1*n2*(n1+n2+1)/12)
    
    return U1, U2, z_score, p_value



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='map to database', formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("-s", "--start", metavar="", required=True, help="position start")
    parser.add_argument("-e", "--endp", metavar="", required=True, help="postion end")
    argv = parser.parse_args()
    start = argv.start
    endp = argv.endp
 
    dataset = pd.read_csv('/data1/data_users/liyy/Reference/iomicsDB/TCM/tcm_fc_undelete.csv',index_col=0)
    pval = pd.read_csv('/data1/data_users/liyy/Reference/iomicsDB/TCM/tcm_pval_undelete.csv',index_col=0)
    
    database = pd.read_csv('/data1/data_users/liyy/test/wangdong/q3/TCM_SIRNA/20251014-1-FC_DEG_100_KD_30_deduplicate.csv',index_col=0)
    
    df = pd.DataFrame()
    for i in range(int(start),int(endp)):
        time1 = datetime.now()
        print(i)
        sigid = dataset.columns[i]
        fc = dataset[sigid]
        pv = pval[sigid]
        
        up = fc[(fc > 0.585) & (pv < 0.05)].dropna().sort_values().tail(50).index.tolist()
        down = fc[(fc < -0.585) & (pv < 0.05)].dropna().sort_values().head(50).index.tolist()

        down = pd.DataFrame({'deg':down,'direction': -1})
        up = pd.DataFrame({'deg':up,'direction': 1})
        query = pd.concat([up,down])

        U1_up, U2_up, z_up, p_up = MWUtest(query, database,1)
        U1_down, U2_down, z_down, p_down = MWUtest(query, database,-1)

        perturbagens = pd.DataFrame({'sigid':database.columns,'z_score_up':z_up,'adjusted_z_score_up':z_up,'z_score_down':z_down,'adjusted_z_score_down':z_down,'U1_up':U1_up,'U2_up':U2_up,'U1_down':U1_down,'U2_down':U2_down,'p_value_up':p_up,'p_value_down':p_down,'fdr':p_up})
        
        perturbagens.loc[perturbagens["U1_up"] > perturbagens["U2_up"], "adjusted_z_score_up"] = abs(perturbagens.loc[perturbagens["U1_up"] > perturbagens["U2_up"], "adjusted_z_score_up"])
        perturbagens.loc[perturbagens["U1_down"] < perturbagens["U2_down"], "adjusted_z_score_down"] = abs(perturbagens.loc[perturbagens["U1_down"] < perturbagens["U2_down"], "adjusted_z_score_down"])
        perturbagens["z-score"] = perturbagens[["adjusted_z_score_up","adjusted_z_score_down"]].mean(axis=1)
        perturbagens["p_value"] = 2 * norm.cdf(perturbagens[["z_score_up","z_score_down"]].mean(axis=1))
        perturbagens = perturbagens[~perturbagens['z-score'].isna()]

        perturbagens['fdr'] = fdrcorrection(perturbagens['fdr'])[1]
        perturbagens.sort_values(by='z-score',ascending=False, inplace=True)
        

        perturbagens['TCM'] = sigid
        perturbagens = perturbagens[['TCM','sigid','z-score','p_value','fdr']]
        
        df = pd.concat([df,perturbagens])
        time2 = datetime.now()
        print(time2 - time1)
    df.to_csv(start+'_'+ endp + "_gene.txt",sep='\t',index=False)
