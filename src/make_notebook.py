"""Gera notebooks/analise_olist.ipynb (rode depois com nbconvert --execute)."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Análise de E-commerce · Olist (2017–2018)

**Autor:** Ykaro Souza · **Dashboard interativo:** [ykaro-ayres.github.io/olist-analise](https://ykaro-ayres.github.io/olist-analise/)

A Olist é um marketplace que conecta pequenos lojistas aos grandes e-commerces do Brasil. O dataset público tem ~100 mil pedidos reais (anonimizados) feitos entre 2016 e 2018.

**Perguntas de negócio**
1. Como as vendas evoluíram e quando os clientes compram?
2. O que mais afeta a satisfação (nota da avaliação)?
3. Onde a logística falha — e quanto isso custa em reputação?
4. Como os clientes pagam?
5. Os clientes voltam a comprar? Onde está a receita?
""")

code("""
import sys
sys.path.append('../src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats

import pipeline as pl

AZUL, LARANJA, VERMELHO, CINZA, TINTA = '#257de0', '#f47230', '#dc3c3d', '#c2c2c2', '#666666'
plt.rcParams.update({
    'figure.figsize': (10, 4.2), 'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': CINZA, 'axes.labelcolor': TINTA, 'xtick.color': TINTA, 'ytick.color': TINTA,
    'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'axes.titleweight': 'bold', 'axes.titlesize': 12, 'axes.titlelocation': 'left',
})
pd.options.display.float_format = '{:,.2f}'.format
""")

md("## 1. Carga e qualidade dos dados\nSão 8 tabelas relacionadas por `order_id`, `customer_id`, `product_id` e `seller_id`.")
code("""
pl.RAW = pl.ROOT / 'data' / 'raw'
t = pl.load_raw()
pd.DataFrame({nome: {'linhas': len(df), 'colunas': df.shape[1], '% células nulas': df.isna().mean().mean() * 100}
              for nome, df in t.items()}).T
""")
code("""
o = t['orders']
print('Período:', o.order_purchase_timestamp.min().date(), 'a', o.order_purchase_timestamp.max().date())
print('Pedidos duplicados:', o.order_id.duplicated().sum())
print('Pedidos com mais de uma avaliação:', t['reviews'].order_id.duplicated().sum())
o.order_status.value_counts(normalize=True).mul(100).round(2).to_frame('% pedidos')
""")
code("""
o.groupby(o.order_purchase_timestamp.dt.to_period('M')).size().to_frame('pedidos').T
""")
md("""
**Decisões de limpeza**
- **Janela:** jan/2017 a ago/2018. Os meses de 2016 e set–out/2018 têm poucos pedidos (início da operação e corte do dataset) e distorceriam tendências.
- **Avaliações duplicadas:** quando um pedido tem mais de uma, fica a mais recente.
- **Pagamento:** pedidos podem ter vários pagamentos (ex.: cartão + voucher); considero o de maior valor como meio principal.
- **Atraso:** `data de entrega real − data estimada` (em dias). Só pedidos com status `delivered` e data de entrega preenchida.
- **Cliente único:** `customer_unique_id` (o `customer_id` muda a cada pedido).
""")
code("""
pedidos = pl.build_orders(t)
itens = pl.build_items(t, pedidos)
entregues = pedidos[pedidos.entregue]
print(f'{len(pedidos):,} pedidos na janela · {len(entregues):,} entregues · {pedidos.customer_unique_id.nunique():,} clientes únicos')
pedidos[['valor_total', 'valor_frete', 'n_itens', 'dias_entrega', 'dias_atraso', 'review_score']].describe().T
""")

md("## 2. Vendas")
code("""
validos = pedidos[pedidos.order_status != 'canceled']
mensal = validos.groupby('mes').agg(pedidos=('order_id', 'nunique'), receita=('valor_total', 'sum'), ticket=('valor_total', 'mean'))

fig, ax = plt.subplots()
ax.plot(mensal.index, mensal.receita / 1e6, color=AZUL, lw=2, marker='o', ms=5)
ax.annotate('Black Friday', xy=('2017-11', mensal.loc['2017-11', 'receita'] / 1e6), xytext=(-70, 8),
            textcoords='offset points', color='#191919')
ax.set_title('Receita mensal (R$ milhões)')
ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('R$ %.1f mi'))
ax.set_ylim(0)
plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.show()

crescimento = mensal.receita['2018-01':'2018-08'].sum() / mensal.receita['2017-01':'2017-08'].sum() - 1
print(f'Receita jan–ago/2018 vs jan–ago/2017: +{crescimento:.0%}')
print(f"Ticket médio estável: R$ {mensal.ticket.min():.0f} a R$ {mensal.ticket.max():.0f}")
""")
code("""
heat = (pedidos.assign(dia=pedidos.order_purchase_timestamp.dt.dayofweek, hora=pedidos.order_purchase_timestamp.dt.hour)
        .pivot_table(index='dia', columns='hora', values='order_id', aggfunc='count'))
fig, ax = plt.subplots(figsize=(10, 3.2))
im = ax.imshow(heat, aspect='auto', cmap='Blues')
ax.set_yticks(range(7), pl.DIAS_PT); ax.set_xticks(range(0, 24, 2)); ax.grid(False)
ax.set_title('Pedidos por dia da semana e hora'); ax.set_xlabel('hora')
fig.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()
""")
code("""
cat = (itens.groupby('categoria').agg(receita=('price', 'sum'), itens=('order_item_id', 'count'),
                                       preco_medio=('price', 'mean'), nota=('review_score', 'mean'))
       .query('itens >= 300').sort_values('receita', ascending=False))
top = cat.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.barh(top.index.str.capitalize(), top.receita / 1e3, color=AZUL, height=0.65)
for y, v in enumerate(top.receita / 1e3):
    ax.text(v + 10, y, f'R$ {v:,.0f} mil', va='center', color=TINTA, fontsize=9)
ax.set_title('Top 10 categorias por receita'); ax.xaxis.set_visible(False); ax.grid(False)
plt.tight_layout(); plt.show()
print('Top 10 categorias =', f"{cat.head(10).receita.sum() / itens.price.sum():.0%}", 'da receita de produtos')
""")

md("## 3. Logística × satisfação\nHipótese: o atraso em relação ao **prazo prometido** pesa mais na nota do que o tempo total de entrega.")
code("""
a = entregues.dropna(subset=['review_score'])
print(f"Pedidos atrasados: {a.atrasado.mean():.1%}")
print(f"Nota média no prazo: {a.loc[~a.atrasado, 'review_score'].mean():.2f} · atrasado: {a.loc[a.atrasado, 'review_score'].mean():.2f}")

# Teste de Mann-Whitney (notas são ordinais, não normais)
u, p = stats.mannwhitneyu(a.loc[~a.atrasado, 'review_score'], a.loc[a.atrasado, 'review_score'], alternative='greater')

p_txt = '< 1e-300' if p < 1e-300 else f'= {p:.1e}'
print(f'Mann-Whitney U (no prazo > atrasado): p-valor {p_txt} -> diferença estatisticamente significativa')
""")
md("""
Mas pedidos atrasados também costumam ser os que demoram mais. Para separar os dois efeitos, comparo a nota **dentro da mesma faixa de tempo de entrega**:
""")
code("""
faixa_tempo = pd.cut(a.dias_entrega, [0, 7, 14, 21, 30, 200], labels=['até 7 dias', '8–14', '15–21', '22–30', '30+'])
controle = a.pivot_table(index=faixa_tempo, columns='atrasado', values='review_score', aggfunc=['mean', 'count'], observed=True)
controle.columns = ['nota no prazo', 'nota atrasado', 'n no prazo', 'n atrasado']
controle['diferença'] = controle['nota no prazo'] - controle['nota atrasado']
controle
""")
code("""
dist = (a.groupby(['atrasado', 'review_score']).size().unstack(0))
dist = dist / dist.sum() * 100
x = np.arange(5)
fig, ax = plt.subplots()
ax.bar(x - 0.2, dist[False], 0.38, color=AZUL, label='No prazo')
ax.bar(x + 0.2, dist[True], 0.38, color=VERMELHO, label='Atrasado')
ax.set_xticks(x, [f'{n}★' for n in range(1, 6)]); ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title('Distribuição das notas: no prazo vs atrasado'); ax.legend(frameon=False)
plt.tight_layout(); plt.show()
""")
code("""
faixas = pd.cut(a.dias_atraso, [-np.inf, -10, -5, 0, 5, 10, np.inf],
                labels=['10+ antes', '5–10 antes', '0–5 antes', '1–5 atraso', '6–10 atraso', '10+ atraso'])
g = a.groupby(faixas, observed=True).agg(nota=('review_score', 'mean'), pedidos=('order_id', 'count'),
                                        pct_1_estrela=('review_score', lambda s: (s == 1).mean() * 100))
fig, ax = plt.subplots()
cores = [AZUL] * 3 + [VERMELHO] * 3
ax.bar(g.index.astype(str), g.nota, color=cores, width=0.65)
for i, v in enumerate(g.nota):
    ax.text(i, v + 0.07, f'{v:.2f}', ha='center', color='#191919')
ax.set_ylim(0, 5); ax.set_title('Nota média por dias de atraso em relação ao prazo')
plt.tight_layout(); plt.show()
g
""")
md("""
> **Insight:** com o mesmo tempo de entrega, o pedido atrasado recebe de 0,5 a 1,8 ponto a menos — um pedido que leva 22–30 dias **dentro do prazo** (3,95) é melhor avaliado que um de 8–14 dias **atrasado** (3,35). E a relação não é linear: é um degrau. Entregar 10 dias antes ou 1 dia antes dá praticamente a mesma nota (~4,1–4,3). Basta **1 dia de atraso** para a média cair para ~3,0, e acima de 5 dias a maioria dos clientes dá 1 estrela. O cliente avalia a **promessa**, não a velocidade.
""")

md("### Geografia")
code("""
print(f"Vendedores em SP: {(t['sellers'].seller_state == 'SP').mean():.0%}")
uf = (entregues.groupby('customer_state').agg(pedidos=('order_id', 'count'), dias_entrega=('dias_entrega', 'median'),
                                               pct_atraso=('atrasado', 'mean'), pct_frete=('pct_frete', 'mean'),
                                               nota=('review_score', 'mean'))
      .assign(pct_atraso=lambda d: d.pct_atraso * 100, pct_frete=lambda d: d.pct_frete * 100))

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(uf.dias_entrega, uf.nota, s=uf.pedidos / 60 + 15, color=AZUL, alpha=0.7, edgecolor='white', lw=1.5)
for s, r in uf.iterrows():
    ax.annotate(s, (r.dias_entrega, r.nota), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8, color=TINTA)
ax.set_xlabel('Dias até a entrega (mediana)'); ax.set_ylabel('Nota média')
ax.set_title('Tempo de entrega × nota por estado (tamanho = pedidos)')
plt.tight_layout(); plt.show()

r, p = stats.spearmanr(uf.dias_entrega, uf.nota)
print(f'Spearman entre estados: {r:.2f} (p={p:.3f})')
uf.sort_values('pct_atraso', ascending=False).head(8)
""")

md("## 4. Pagamentos")
code("""
pg = validos.dropna(subset=['payment_type']).query("payment_type != 'not_defined'")
resumo = pg.groupby('payment_type').agg(pedidos=('order_id', 'count'), ticket=('valor_total', 'mean'))
resumo['%'] = resumo.pedidos / resumo.pedidos.sum() * 100
display(resumo.sort_values('pedidos', ascending=False).rename(index=pl.PAGAMENTO_PT))

cc = pg[pg.payment_type == 'credit_card']
parc = cc.groupby(pd.cut(cc.payment_installments, [0, 1, 3, 6, 10, 24], labels=['1x', '2–3x', '4–6x', '7–10x', '11x+']),
                  observed=True).valor_total.agg(['count', 'mean'])
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(parc.index.astype(str), parc['mean'], color=AZUL, width=0.6)
for i, v in enumerate(parc['mean']):
    ax.text(i, v + 6, f'R$ {v:.0f}', ha='center', color=TINTA)
ax.set_title('Ticket médio por número de parcelas (cartão)'); ax.grid(axis='x', visible=False)
plt.tight_layout(); plt.show()
""")

md("## 5. Clientes: recompra e segmentação RFM")
code("""
freq = pedidos.groupby('customer_unique_id').order_id.nunique()
print(f'Clientes que compraram só uma vez: {(freq == 1).mean():.1%}')

rfm = pl.rfm(pedidos)
seg = rfm.groupby('segmento').agg(clientes=('R', 'size'), receita=('monetario', 'sum'),
                                  gasto_medio=('monetario', 'mean'), recencia_mediana=('recencia', 'median'))
seg['% clientes'] = seg.clientes / seg.clientes.sum() * 100
seg['% receita'] = seg.receita / seg.receita.sum() * 100
seg = seg.sort_values('receita', ascending=False)

fig, ax = plt.subplots(figsize=(10, 4))
y = np.arange(len(seg))
ax.barh(y - 0.2, seg['% clientes'], 0.38, color=AZUL, label='% dos clientes')
ax.barh(y + 0.2, seg['% receita'], 0.38, color=LARANJA, label='% da receita')
ax.set_yticks(y, seg.index); ax.invert_yaxis(); ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.set_title('Segmentos RFM'); ax.legend(frameon=False, loc='lower right')
plt.tight_layout(); plt.show()
seg
""")
md("""
**Como os segmentos foram definidos:** como 97% dos clientes compram uma única vez, a frequência vira binária (1 compra vs 2+). Recência e valor monetário são divididos em quartis.
- **Campeões / Recorrentes em risco:** 2+ compras, recentes ou não
- **Novos de alto valor / Novos:** compra recente (quartis superiores de recência), com gasto alto ou baixo
- **Alto valor adormecidos / Adormecidos:** compra antiga, com gasto alto ou baixo
""")

md("""
## 6. Conclusões e recomendações

| # | Achado | Recomendação |
|---|---|---|
| 1 | Atraso de 1+ dia derruba a nota de ~4,2 para ~2,3; 54% dos atrasados dão 1 estrela | Calibrar a data estimada por rota (prometer o que se cumpre) e avisar o cliente proativamente sobre atrasos |
| 2 | ~60% dos vendedores estão em SP; Norte/Nordeste esperam 2× mais e pagam mais frete proporcionalmente | Atrair vendedores locais / centros de distribuição no Nordeste |
| 3 | 97% dos clientes compram uma única vez | Programa de fidelidade, cupom pós-entrega e remarketing |
| 4 | "Alto valor adormecidos" ≈ 23% dos clientes e ≈ 37% da receita | Campanha de reativação segmentada para esse público |

**Limitações:** o dataset não traz custos/margem, nem dados de marketing por pedido; a nota pode ser influenciada por fatores não observados (qualidade do produto, atendimento do vendedor). A análise mostra associação, não causalidade — um teste A/B de prazos estimados confirmaria o efeito.
""")

code("""
# Exporta métricas para o dashboard (docs/data.json)
_ = pl.main()
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "analise_olist.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("notebook gerado:", out)
