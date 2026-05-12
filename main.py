import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import gc
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report, f1_score)

import warnings
warnings.filterwarnings('ignore')

# CONFIGURACOES - SAO GONCALO / RJ

CONFIG = {
    'MUNICIPIO_NOME': 'Sao Goncalo',
    'ESTADO_SIGLA': 'RJ',
    'ESTADO_CODIGO': 33,
    'MUNICIPIO_CODIGO': 330490,
    'ANOS': [2019, 2020, 2021, 2022, 2023, 2024, 2025],
    'LIMITE_BAIXO': 10,
    'LIMITE_MEDIO': 100,
    'TEST_SIZE': 0.3,
    'RANDOM_STATE': 42,
    'PASTA_DADOS_BRUTOS': 'dados_brutos',
    'PASTA_DADOS_PROCESSADOS': 'dados_processados',
    'PASTA_RESULTADOS': 'resultados',
}

# FUNCOES
def criar_pastas():
    for pasta in [CONFIG['PASTA_DADOS_PROCESSADOS'], CONFIG['PASTA_RESULTADOS']]:
        os.makedirs(pasta, exist_ok=True)

def processar_arquivo(caminho_arquivo):
    nome = os.path.basename(caminho_arquivo)
    print(f"  {nome}...", end=' ')
    
    try:
        # Ler colunas necessarias
        df = pd.read_csv(
            caminho_arquivo,
            encoding='latin1', sep=',',
            usecols=['DT_NOTIFIC', 'SG_UF', 'ID_MN_RESI'],
            dtype={'SG_UF': str, 'ID_MN_RESI': str, 'DT_NOTIFIC': str},
            low_memory=False, on_bad_lines='skip'
        )
        
        # Filtrar estado e municipio
        df = df[(df['SG_UF'].str.strip() == str(CONFIG['ESTADO_CODIGO'])) & 
                (df['ID_MN_RESI'].str.strip() == str(CONFIG['MUNICIPIO_CODIGO']))]
        
        n = len(df)
        
        if n == 0:
            print("0")
            return pd.DataFrame(columns=['ANO', 'MES'])
        
        # Converter data
        df['DT_NOTIFIC'] = pd.to_datetime(df['DT_NOTIFIC'], format='mixed', errors='coerce', dayfirst=False)
        df = df.dropna(subset=['DT_NOTIFIC'])
        
        # Criar ano e mes
        df['ANO'] = df['DT_NOTIFIC'].dt.year.astype(int)
        df['MES'] = df['DT_NOTIFIC'].dt.month.astype(int)
        
        # Filtrar periodo
        df = df[df['ANO'].isin(CONFIG['ANOS'])]
        
        # Agrupar por ano/mes e contar
        df_agg = df.groupby(['ANO', 'MES']).size().reset_index(name='CASOS')
        
        print(f"{n} registros -> {len(df_agg)} meses")
        return df_agg
        
    except Exception as e:
        print(f"ERRO: {e}")
        return pd.DataFrame(columns=['ANO', 'MES', 'CASOS'])

def carregar_dados():
    print("\n" + "="*60)
    print("1. CARREGANDO DADOS")
    print("="*60)
    
    pasta = CONFIG['PASTA_DADOS_BRUTOS']
    arquivos = sorted([f for f in os.listdir(pasta) if f.endswith('.csv')])
    
    if not arquivos:
        print("ERRO: Nenhum arquivo CSV!")
        sys.exit(1)
    
    print(f"\nArquivos: {len(arquivos)}")
    print(f"Local: {CONFIG['MUNICIPIO_NOME']}/{CONFIG['ESTADO_SIGLA']}\n")
    
    lista = []
    for arq in arquivos:
        df_f = processar_arquivo(os.path.join(pasta, arq))
        if len(df_f) > 0:
            lista.append(df_f)
        gc.collect()
    
    if not lista:
        print(f"\nERRO: Nenhum registro!")
        sys.exit(1)
    
    # Combinar todos os meses
    df_todos = pd.concat(lista, ignore_index=True)
    
    # Agrupar novamente (por seguranca)
    df_final = df_todos.groupby(['ANO', 'MES'], as_index=False)['CASOS'].sum()
    df_final = df_final.sort_values(['ANO', 'MES']).reset_index(drop=True)
    
    print(f"\nTOTAL: {df_final['CASOS'].sum():,} casos em {len(df_final)} meses")
    print(f"Periodo: {df_final['ANO'].min()}-{df_final['ANO'].max()}")
    
    return df_final

def classificar_risco(df):
    print("\n" + "="*60)
    print("2. CLASSIFICACAO DE RISCO")
    print("="*60)
    
    df['PERIODO'] = df['ANO'].astype(str) + '-' + df['MES'].astype(str).str.zfill(2)
    
    def classificar(c):
        if c <= CONFIG['LIMITE_BAIXO']: return 'BAIXO'
        elif c <= CONFIG['LIMITE_MEDIO']: return 'MEDIO'
        else: return 'ALTO'
    
    df['RISCO'] = df['CASOS'].apply(classificar)
    
    print(f"\nEstatisticas:")
    print(f"  Media: {df['CASOS'].mean():.1f} casos/mes")
    print(f"  Mediana: {df['CASOS'].median():.0f} casos/mes")
    print(f"  Min: {df['CASOS'].min()} | Max: {df['CASOS'].max()}")
    print(f"  Desvio padrao: {df['CASOS'].std():.1f}")
    
    print(f"\nLimites: Baixo<={CONFIG['LIMITE_BAIXO']} | Medio<={CONFIG['LIMITE_MEDIO']} | Alto>{CONFIG['LIMITE_MEDIO']}")
    print(f"Distribuicao:")
    for r in ['BAIXO', 'MEDIO', 'ALTO']:
        c = (df['RISCO'] == r).sum()
        print(f"  {r}: {c} meses ({c/len(df)*100:.1f}%)")
    
    if df['RISCO'].nunique() < 2:
        print("\nERRO: Apenas 1 classe! Ajuste os limites!")
        sys.exit(1)
    
    return df

def gerar_graficos(df):
    print("\n" + "="*60)
    print("3. GRAFICOS")
    print("="*60)
    
    muni, uf = CONFIG['MUNICIPIO_NOME'], CONFIG['ESTADO_SIGLA']
    anos_str = f"{CONFIG['ANOS'][0]}-{CONFIG['ANOS'][-1]}"
    plt.style.use('seaborn-v0_8-darkgrid')
    meses = ['Jan','Fev','Mar','Abr','Mai','Jun','Jul','Ago','Set','Out','Nov','Dez']
    res = CONFIG['PASTA_RESULTADOS']
    
    # 1. Barras
    print("Grafico 1/7...")
    fig, ax = plt.subplots(figsize=(14,7))
    dados = df.groupby('MES')['CASOS'].sum()
    cores = ['#8b0000' if v==dados.max() else '#e74c3c' for v in dados.values]
    ax.bar(meses, dados.values, color=cores, edgecolor='darkred', linewidth=1.2)
    ax.set_title(f'Total de Casos de Dengue por Mes\n{muni}/{uf} ({anos_str})', fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('Mes', fontweight='bold')
    ax.set_ylabel('Casos', fontweight='bold')
    for i, v in enumerate(dados.values):
        ax.text(i, v+max(dados.values)*0.02, f'{v:,}', ha='center', fontweight='bold', fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(f'{res}/01_casos_por_mes.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Serie temporal
    print("Grafico 2/7...")
    fig, ax = plt.subplots(figsize=(16,7))
    ax.plot(range(len(df)), df['CASOS'], color='#2c3e50', linewidth=2, alpha=0.6, marker='o', markersize=4)
    cores_r = {'BAIXO':'#27ae60', 'MEDIO':'#f39c12', 'ALTO':'#e74c3c'}
    for risco in ['BAIXO','MEDIO','ALTO']:
        m = df['RISCO']==risco
        if m.any():
            ax.scatter(df[m].index, df[m]['CASOS'], c=cores_r[risco], label=risco, s=70, zorder=5, edgecolors='black', linewidth=0.5)
    ax.axhline(CONFIG['LIMITE_BAIXO'], color='green', linestyle='--', alpha=0.5, label=f'Limite Baixo ({CONFIG["LIMITE_BAIXO"]})')
    ax.axhline(CONFIG['LIMITE_MEDIO'], color='red', linestyle='--', alpha=0.5, label=f'Limite Alto ({CONFIG["LIMITE_MEDIO"]})')
    ax.set_title(f'Evolucao Temporal - {muni}/{uf} ({anos_str})', fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('Mes Sequencial', fontweight='bold')
    ax.set_ylabel('Casos', fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(f'{res}/02_serie_temporal.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Pizza + Barras
    print("Grafico 3/7...")
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(14,6))
    dist = df['RISCO'].value_counts()
    cores_p = ['#27ae60','#f39c12','#e74c3c']
    ax1.pie(dist.values, labels=[f'{c}\n({v} meses)' for c,v in zip(dist.index,dist.values)], 
            autopct='%1.1f%%', colors=cores_p[:len(dist)], startangle=90, textprops={'fontsize':11})
    ax1.set_title('Proporcao', fontweight='bold')
    bars = ax2.bar(dist.index, dist.values, color=cores_p[:len(dist)], edgecolor='black', linewidth=1.5)
    ax2.set_title('Contagem', fontweight='bold')
    ax2.set_ylabel('Meses', fontweight='bold')
    for b,v in zip(bars, dist.values):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, str(v), ha='center', fontweight='bold', fontsize=14)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    plt.suptitle(f'Distribuicao das Classes - {muni}/{uf}', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{res}/03_distribuicao_classes.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Heatmap
    print("Grafico 4/7...")
    try:
        pvt = df.pivot_table(values='CASOS', index='MES', columns='ANO', aggfunc='sum')
        fig, ax = plt.subplots(figsize=(14,8))
        sns.heatmap(pvt, annot=True, fmt='.0f', cmap='YlOrRd', linewidths=1.5, linecolor='white', 
                   ax=ax, cbar_kws={'label':'Casos'}, annot_kws={'fontweight':'bold','fontsize':10})
        ax.set_title(f'Casos por Mes e Ano - {muni}/{uf}', fontsize=15, fontweight='bold', pad=15)
        ax.set_xlabel('Ano', fontweight='bold')
        ax.set_ylabel('Mes', fontweight='bold')
        ax.set_yticklabels(meses, rotation=0)
        plt.tight_layout()
        plt.savefig(f'{res}/04_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"  AVISO: {e}")
    
    print("Graficos salvos!")

def preparar_ml(df):
    print("\n" + "="*60)
    print("4. PREPARANDO ML")
    print("="*60)
    
    df_ml = df.copy()
    df_ml['MES_SIN'] = np.sin(2*np.pi*df_ml['MES']/12)
    df_ml['MES_COS'] = np.cos(2*np.pi*df_ml['MES']/12)
    df_ml['LAG_1'] = df_ml['CASOS'].shift(1)
    df_ml['LAG_2'] = df_ml['CASOS'].shift(2)
    df_ml['LAG_3'] = df_ml['CASOS'].shift(3)
    df_ml['MEDIA_3'] = df_ml['CASOS'].rolling(3).mean()
    
    antes = len(df_ml)
    df_ml = df_ml.dropna().reset_index(drop=True)
    print(f"Amostras: {antes} -> {len(df_ml)}")
    print(f"Classes: {df_ml['RISCO'].value_counts().to_dict()}")
    
    features = ['MES','MES_SIN','MES_COS','LAG_1','LAG_2','LAG_3','MEDIA_3']
    X = df_ml[features].values.astype('float32')
    y = df_ml['RISCO'].values
    
    return X, y, df_ml

def treinar_modelos(X_train, X_test, y_train, y_test, le):
    print("\n" + "="*60)
    print("5. TREINANDO MODELOS")
    print("="*60)
    
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    
    modelos = {
        'Arvore de Decisao': DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(C=1.0, kernel='rbf', gamma='scale', random_state=42)
    }
    
    resultados = {}
    
    for nome, mod in modelos.items():
        usar_scaled = nome in ['Naive Bayes', 'SVM']
        mod.fit(X_tr_s if usar_scaled else X_train, y_train)
        y_pred = mod.predict(X_te_s if usar_scaled else X_test)
        
        resultados[nome] = {
            'acuracia': accuracy_score(y_test, y_pred),
            'precisao': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'y_pred': y_pred
        }
        print(f"  {nome}: Acc={resultados[nome]['acuracia']:.2%} | F1={resultados[nome]['f1']:.2%}")
    
    return resultados

def avaliar_modelos(resultados, y_test, le):
    print("\n" + "="*60)
    print("6. AVALIACAO")
    print("="*60)
    
    muni, uf = CONFIG['MUNICIPIO_NOME'], CONFIG['ESTADO_SIGLA']
    res = CONFIG['PASTA_RESULTADOS']
    
    # Matrizes
    fig, axes = plt.subplots(1, 3, figsize=(18,6))
    for i, (nome, r) in enumerate(resultados.items()):
        cm = confusion_matrix(y_test, r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, 
                   yticklabels=le.classes_, ax=axes[i], cbar=False, annot_kws={'fontweight':'bold','fontsize':14})
        axes[i].set_title(nome, fontweight='bold', fontsize=13)
    plt.suptitle(f'Matrizes de Confusao - {muni}/{uf}', fontweight='bold', fontsize=15)
    plt.tight_layout()
    plt.savefig(f'{res}/05_matrizes.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    for nome, r in resultados.items():
        print(f"\n{nome}:")
        print(classification_report(y_test, r['y_pred'], target_names=le.classes_, zero_division=0))
    
    # Comparativo
    df_comp = pd.DataFrame({n: {'Acuracia':r['acuracia'],'Precisao':r['precisao'],
                                 'Recall':r['recall'],'F1':r['f1']} for n,r in resultados.items()}).T
    print(f"\nTabela:\n{df_comp.round(4).to_string()}")
    
    fig, ax = plt.subplots(figsize=(12,7))
    df_comp.plot(kind='bar', ax=ax, edgecolor='black', linewidth=1.2)
    ax.set_title(f'Comparacao - {muni}/{uf}', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 1.25)
    ax.legend(bbox_to_anchor=(1.05, 1))
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    for c in ax.containers:
        ax.bar_label(c, fmt='%.3f', fontsize=9, padding=3)
    plt.tight_layout()
    plt.savefig(f'{res}/06_comparacao.png', dpi=150, bbox_inches='tight')
    plt.close()

def validacao_cruzada(X, y):
    print("\n" + "="*60)
    print("7. VALIDACAO CRUZADA")
    print("="*60)
    
    muni, uf = CONFIG['MUNICIPIO_NOME'], CONFIG['ESTADO_SIGLA']
    res = CONFIG['PASTA_RESULTADOS']
    
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    
    modelos = {
        'Arvore de Decisao': DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42),
        'Naive Bayes': GaussianNB(),
        'SVM': SVC(C=1.0, kernel='rbf', gamma='scale', random_state=42)
    }
    
    n_folds = min(5, len(X))
    
    for nome, mod in modelos.items():
        usar = nome in ['Naive Bayes','SVM']
        scores = cross_val_score(mod, X_s if usar else X, y, cv=n_folds, scoring='accuracy')
        print(f"  {nome}: {scores.mean():.2%} (+/- {scores.std():.2%})")
    
    fig, ax = plt.subplots(figsize=(10,6))
    cores = ['#e74c3c','#3498db','#2ecc71']
    for i, (nome, mod) in enumerate(modelos.items()):
        usar = nome in ['Naive Bayes','SVM']
        scores = cross_val_score(mod, X_s if usar else X, y, cv=n_folds, scoring='accuracy')
        ax.errorbar(i, scores.mean(), yerr=scores.std(), fmt='o', capsize=12, markersize=15, 
                   color=cores[i], label=f"{nome}\n({scores.mean():.1%})")
    ax.set_xticks(range(3))
    ax.set_xticklabels(modelos.keys())
    ax.set_ylim(0, 1.15)
    ax.set_title(f'Validacao Cruzada - {muni}/{uf}', fontsize=15, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(f'{res}/07_crossval.png', dpi=150, bbox_inches='tight')
    plt.close()

def gerar_resumo(df, resultados):
    print("\n" + "="*60)
    print("8. RESUMO FINAL")
    print("="*60)
    
    muni, uf = CONFIG['MUNICIPIO_NOME'], CONFIG['ESTADO_SIGLA']
    melhor = max(resultados.items(), key=lambda x: x[1]['acuracia'])
    
    txt = f"""
======================================================================
PROJETO: DETECCAO DE RISCO DE SURTO DE DENGUE COM IA
{muni}/{uf} - Codigo IBGE: {CONFIG['MUNICIPIO_CODIGO']}
======================================================================

PERIODO: {CONFIG['ANOS'][0]}-{CONFIG['ANOS'][-1]}
MESES: {len(df)} | TOTAL CASOS: {df['CASOS'].sum():,}

LIMITES: Baixo<={CONFIG['LIMITE_BAIXO']} | Medio<={CONFIG['LIMITE_MEDIO']} | Alto>{CONFIG['LIMITE_MEDIO']}

ESTATISTICAS: Media={df['CASOS'].mean():.1f} | Mediana={df['CASOS'].median():.0f} | Max={df['CASOS'].max()} | Min={df['CASOS'].min()}

DISTRIBUICAO:
"""
    for r in ['BAIXO', 'MEDIO', 'ALTO']:
        c = (df['RISCO']==r).sum()
        txt += f"  {r}: {c} meses ({c/len(df)*100:.1f}%)\n"
    
    txt += f"\nMODELOS:\n"
    for n, r in resultados.items():
        txt += f"  {n}: Acc={r['acuracia']:.2%} F1={r['f1']:.2%}\n"
    
    txt += f"\nMELHOR: {melhor[0]} ({melhor[1]['acuracia']:.2%})\n"
    txt += f"\n======================================================================\n"
    
    print(txt)
    
    with open(f'{CONFIG["PASTA_RESULTADOS"]}/resumo_final.txt', 'w', encoding='utf-8') as f:
        f.write(txt)

# MAIN

def main():
    print(f"\n{'='*60}")
    print(f"DETECCAO DE SURTO DE DENGUE COM IA")
    print(f"{CONFIG['MUNICIPIO_NOME']}/{CONFIG['ESTADO_SIGLA']}")
    print(f"{'='*60}")
    print(f"Inicio: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    
    criar_pastas()
    
    # 1. Carregar dados
    df_mensal = carregar_dados()
    
    # 2. Classificar risco
    df_mensal = classificar_risco(df_mensal)
    
    # 3. Graficos
    gerar_graficos(df_mensal)
    
    # 4. Preparar ML
    X, y, df_ml = preparar_ml(df_mensal)
    
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"\nMapeamento: {dict(zip(le.classes_, range(len(le.classes_))))}")
    
    # 5. Dividir
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=CONFIG['TEST_SIZE'], 
        random_state=CONFIG['RANDOM_STATE'], stratify=y_enc
    )
    print(f"Divisao: Treino={len(X_tr)} | Teste={len(X_te)}")
    
    # 6. Treinar
    resultados = treinar_modelos(X_tr, X_te, y_tr, y_te, le)
    
    # 7. Avaliar
    avaliar_modelos(resultados, y_te, le)
    
    # 8. Validacao cruzada
    validacao_cruzada(X, y_enc)
    
    # 9. Resumo
    gerar_resumo(df_mensal, resultados)
    
    print(f"\n{'='*60}")
    print(f"PROJETO CONCLUIDO COM SUCESSO!")
    print(f"Resultados: {os.path.abspath(CONFIG['PASTA_RESULTADOS'])}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()