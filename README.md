# 📦 Análise de E-commerce · Olist (2017–2018)

**O atraso na entrega derruba a avaliação — e a Olist quase não tem cliente recorrente.**

Análise exploratória de **99 mil pedidos reais** do marketplace brasileiro Olist: vendas, logística, satisfação do cliente, pagamentos e segmentação RFM, com pipeline em Python, testes estatísticos e um dashboard interativo publicado no GitHub Pages.

### 🔗 [Ver o dashboard interativo](https://ykaro-ayres.github.io/olist-analise/) · [Ver o notebook](notebooks/analise_olist.ipynb)

[![Prévia do dashboard](docs/img/preview.png)](https://ykaro-ayres.github.io/olist-analise/)

---

## 🎯 Perguntas de negócio

1. Como as vendas evoluíram e quando os clientes compram?
2. O que mais afeta a satisfação (nota da avaliação)?
3. Onde a logística falha — e quanto isso custa em reputação?
4. Como os clientes pagam?
5. Os clientes voltam a comprar? Onde está a receita?

## 💡 Principais achados

| | Achado |
|---|---|
| 🚚 | **54% dos clientes com pedido atrasado dão 1 estrela** (contra 6,8% dos que receberam no prazo). Nota média: **4,28 no prazo vs 2,26 atrasado**. |
| ⏱️ | O cliente avalia a **promessa**, não a velocidade: com o mesmo tempo de entrega, o pedido atrasado recebe de 0,5 a 1,8 ponto a menos. Um pedido de 22–30 dias no prazo é mais bem avaliado (3,95) que um de 8–14 dias atrasado (3,35). |
| 🗺️ | ~60% dos vendedores estão em SP. A entrega leva **8,7 dias** (mediana) no Sudeste e **17–20 dias** no Norte/Nordeste; AL e MA têm mais de 17% de atrasos. |
| 📈 | Receita de jan–ago/2018 **+140%** sobre o mesmo período de 2017; a Black Friday 2017 foi o maior pico da série. |
| 💳 | 75% pagam com cartão de crédito, e o ticket cresce com o parcelamento: R$ 101 à vista → R$ 334 em 7–10x. |
| 🔁 | **96,9% dos clientes compraram uma única vez.** O segmento “Alto valor adormecidos” é 23% da base e 37% da receita. |

## 🧭 Recomendações

1. **Prometer prazos realistas** — calibrar a data estimada por rota e avisar o cliente proativamente sobre atrasos.
2. **Atacar Norte e Nordeste** — atrair vendedores locais ou centros de distribuição para reduzir prazo e frete.
3. **Criar recompra** — programa de fidelidade, cupom pós-entrega e remarketing.
4. **Reativar clientes de alto valor** — campanha segmentada para quem gastou muito e não volta há quase um ano.

## 🛠️ Stack e técnicas

- **Python:** pandas, NumPy, SciPy, Matplotlib
- **Visualização interativa:** Plotly.js (dashboard estático em HTML, hospedado no GitHub Pages)
- **Técnicas:** limpeza e modelagem relacional de 8 tabelas, engenharia de atributos (atraso, % de frete), teste de Mann-Whitney, análise controlada por faixa de tempo de entrega, correlação de Spearman, segmentação RFM

## 📁 Estrutura

```
olist-analise/
├── data/
│   └── raw/                  # 8 CSVs originais da Olist
├── notebooks/
│   └── analise_olist.ipynb   # análise completa, com gráficos e conclusões
├── src/
│   ├── pipeline.py           # carga, limpeza, junção e métricas -> docs/data.json
│   ├── build_dashboard.py    # injeta os dados no template -> docs/index.html
│   └── make_notebook.py      # gera o notebook
├── dashboard/
│   └── template.html         # template do dashboard
├── docs/                     # site publicado no GitHub Pages
│   ├── index.html
│   ├── data.json
│   └── img/preview.png
└── requirements.txt
```

## ▶️ Como reproduzir

```bash
git clone https://github.com/ykaro-ayres/olist-analise.git
cd olist-analise
pip install -r requirements.txt

python src/pipeline.py          # processa os dados e gera docs/data.json
python src/build_dashboard.py   # gera docs/index.html
jupyter notebook notebooks/analise_olist.ipynb
```

## 📚 Dados

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle), licença **CC BY-NC-SA 4.0**. Dados reais e anonimizados de ~100 mil pedidos entre 2016 e 2018. A análise usa a janela **jan/2017 – ago/2018**, que tem volume completo mês a mês.

**Limitações:** o dataset não traz custos, margem nem dados de marketing por pedido, e a análise mostra associação, não causalidade. Um teste A/B de prazos estimados confirmaria o efeito do atraso na nota.

---

Feito por **Ykaro Ayres** · [Portfólio](https://ykaro-ayres.github.io/Portifolio/)
