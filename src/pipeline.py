"""
Pipeline de dados - Olist E-commerce
Carrega os CSVs brutos, limpa, junta as tabelas e gera as métricas
usadas no notebook e no dashboard (docs/data.json).

Uso:
    python src/pipeline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"

# Janela de análise: meses com volume completo (set/2016-dez/2016 e set-out/2018 têm poucos pedidos)
START, END = "2017-01-01", "2018-08-31 23:59:59"

UF_REGIAO = {
    "AC": "Norte", "AP": "Norte", "AM": "Norte", "PA": "Norte", "RO": "Norte", "RR": "Norte", "TO": "Norte",
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste", "PB": "Nordeste",
    "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste", "SE": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
}

PAGAMENTO_PT = {
    "credit_card": "Cartão de crédito", "boleto": "Boleto",
    "voucher": "Voucher", "debit_card": "Cartão de débito",
}

DIAS_PT = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]


# --------------------------------------------------------------------------- #
# 1. Carga
# --------------------------------------------------------------------------- #
def load_raw() -> dict[str, pd.DataFrame]:
    date_cols = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    return {
        "orders": pd.read_csv(RAW / "olist_orders_dataset.csv", parse_dates=date_cols),
        "items": pd.read_csv(RAW / "olist_order_items_dataset.csv"),
        "payments": pd.read_csv(RAW / "olist_order_payments_dataset.csv"),
        "reviews": pd.read_csv(RAW / "olist_order_reviews_dataset.csv",
                               parse_dates=["review_creation_date"]),
        "customers": pd.read_csv(RAW / "olist_customers_dataset.csv"),
        "products": pd.read_csv(RAW / "olist_products_dataset.csv"),
        "sellers": pd.read_csv(RAW / "olist_sellers_dataset.csv"),
    }


# --------------------------------------------------------------------------- #
# 2. Limpeza e tabela de pedidos (1 linha por pedido)
# --------------------------------------------------------------------------- #
def build_orders(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    o = t["orders"].copy()
    o = o[(o.order_purchase_timestamp >= START) & (o.order_purchase_timestamp <= END)]

    # Itens -> valores por pedido
    it = t["items"].groupby("order_id").agg(
        n_itens=("order_item_id", "count"),
        valor_produtos=("price", "sum"),
        valor_frete=("freight_value", "sum"),
        n_vendedores=("seller_id", "nunique"),
    )

    # Avaliações: alguns pedidos têm mais de uma review -> fica a mais recente
    rv = (t["reviews"].sort_values("review_creation_date")
          .drop_duplicates("order_id", keep="last")
          .set_index("order_id")[["review_score", "review_comment_message"]])
    rv["tem_comentario"] = rv.review_comment_message.notna()
    rv = rv.drop(columns="review_comment_message")

    # Pagamento principal (maior valor) e parcelas
    pay = (t["payments"].sort_values("payment_value", ascending=False)
           .drop_duplicates("order_id")
           .set_index("order_id")[["payment_type", "payment_installments"]])

    df = (o.merge(t["customers"], on="customer_id", how="left")
            .join(it, on="order_id").join(rv, on="order_id").join(pay, on="order_id"))

    df["valor_total"] = df.valor_produtos + df.valor_frete
    df["regiao"] = df.customer_state.map(UF_REGIAO)
    df["mes"] = df.order_purchase_timestamp.dt.to_period("M").astype(str)

    entregue = df.order_status.eq("delivered") & df.order_delivered_customer_date.notna()
    df["entregue"] = entregue
    df["dias_entrega"] = np.where(
        entregue,
        (df.order_delivered_customer_date - df.order_purchase_timestamp).dt.total_seconds() / 86400,
        np.nan,
    )
    # positivo = atrasado; negativo = chegou antes da data prometida
    df["dias_atraso"] = np.where(
        entregue,
        (df.order_delivered_customer_date.dt.normalize() - df.order_estimated_delivery_date).dt.days,
        np.nan,
    )
    df["atrasado"] = df.dias_atraso > 0
    df["pct_frete"] = df.valor_frete / df.valor_total
    return df


def build_items(t: dict[str, pd.DataFrame], orders: pd.DataFrame) -> pd.DataFrame:
    tr = pd.read_csv(RAW / "product_category_name_translation.csv", encoding="utf-8-sig")
    prod = t["products"][["product_id", "product_category_name"]]
    it = (t["items"].merge(prod, on="product_id", how="left")
          .merge(orders[["order_id", "review_score", "entregue", "atrasado", "customer_state"]],
                 on="order_id", how="inner"))
    it["categoria"] = (it.product_category_name.fillna("sem_categoria")
                       .str.replace("_", " ").str.replace(r"\s+\d+$", "", regex=True))
    return it


# --------------------------------------------------------------------------- #
# 3. Métricas
# --------------------------------------------------------------------------- #
def rfm(orders: pd.DataFrame) -> pd.DataFrame:
    d = orders[orders.entregue]
    ref = d.order_purchase_timestamp.max() + pd.Timedelta(days=1)
    r = d.groupby("customer_unique_id").agg(
        recencia=("order_purchase_timestamp", lambda s: (ref - s.max()).days),
        frequencia=("order_id", "nunique"),
        monetario=("valor_total", "sum"),
    )
    r["R"] = pd.qcut(r.recencia, 4, labels=[4, 3, 2, 1]).astype(int)
    r["M"] = pd.qcut(r.monetario, 4, labels=[1, 2, 3, 4]).astype(int)
    r["F"] = np.where(r.frequencia > 1, 4, 1)  # >97% compram uma vez: F vira binário

    def seg(x):
        if x.F == 4 and x.R >= 3:
            return "Campeões"
        if x.F == 4:
            return "Recorrentes em risco"
        if x.R >= 3 and x.M >= 3:
            return "Novos de alto valor"
        if x.R >= 3:
            return "Novos"
        if x.M >= 3:
            return "Alto valor adormecidos"
        return "Adormecidos"

    r["segmento"] = r.apply(seg, axis=1)
    return r


def compute_metrics(orders: pd.DataFrame, items: pd.DataFrame) -> dict:
    d = orders[orders.entregue]
    m: dict = {}

    # KPIs
    m["kpis"] = {
        "pedidos": int(orders.order_id.nunique()),
        "clientes": int(orders.customer_unique_id.nunique()),
        "receita": round(float(orders.loc[orders.order_status != "canceled", "valor_total"].sum()), 2),
        "ticket_medio": round(float(orders.loc[orders.order_status != "canceled", "valor_total"].mean()), 2),
        "nota_media": round(float(orders.review_score.mean()), 2),
        "dias_entrega_mediana": round(float(d.dias_entrega.median()), 1),
        "pct_atraso": round(float(d.atrasado.mean() * 100), 1),
        "pct_recompra": round(float((orders.groupby("customer_unique_id").order_id.nunique() > 1).mean() * 100), 1),
        "periodo": "jan/2017 – ago/2018",
    }

    # Série mensal
    mensal = (orders[orders.order_status != "canceled"].groupby("mes")
              .agg(pedidos=("order_id", "nunique"), receita=("valor_total", "sum"),
                   ticket=("valor_total", "mean")).reset_index())
    m["mensal"] = mensal.round(2).to_dict("list")

    # Dia da semana x hora
    ts = orders.order_purchase_timestamp
    heat = (orders.assign(dow=ts.dt.dayofweek, hora=ts.dt.hour)
            .pivot_table(index="dow", columns="hora", values="order_id", aggfunc="count", fill_value=0))
    m["heatmap"] = {"dias": DIAS_PT, "horas": list(range(24)), "z": heat.values.tolist()}

    # Atraso x nota (o insight principal)
    bins = [-np.inf, -10, -5, 0, 5, 10, np.inf]
    labels = ["10+ dias antes", "5–10 dias antes", "Até 5 dias antes / no dia",
              "1–5 dias atrasado", "6–10 dias atrasado", "10+ dias atrasado"]
    a = d.dropna(subset=["review_score"]).copy()
    a["faixa"] = pd.cut(a.dias_atraso, bins=bins, labels=labels)
    g = a.groupby("faixa", observed=True).agg(
        nota=("review_score", "mean"), pedidos=("order_id", "count"),
        pct_1estrela=("review_score", lambda s: (s == 1).mean() * 100)).reset_index()
    g["faixa"] = g.faixa.astype(str)
    m["atraso_nota"] = g.round(2).to_dict("list")

    m["nota_no_prazo"] = round(float(a.loc[~a.atrasado, "review_score"].mean()), 2)
    m["nota_atrasado"] = round(float(a.loc[a.atrasado, "review_score"].mean()), 2)
    m["pct_1estrela_no_prazo"] = round(float((a.loc[~a.atrasado, "review_score"] == 1).mean() * 100), 1)
    m["pct_1estrela_atrasado"] = round(float((a.loc[a.atrasado, "review_score"] == 1).mean() * 100), 1)

    dist = a.groupby(["atrasado", "review_score"]).size().unstack(0, fill_value=0)
    dist = (dist / dist.sum() * 100).round(1)
    m["dist_notas"] = {"nota": dist.index.astype(int).tolist(),
                       "no_prazo": dist[False].tolist(), "atrasado": dist[True].tolist()}

    # Atraso mensal (série)
    at_m = d.groupby("mes").agg(pct_atraso=("atrasado", "mean"), nota=("review_score", "mean")).reset_index()
    at_m["pct_atraso"] *= 100
    m["atraso_mensal"] = at_m.round(2).to_dict("list")

    # Estados
    uf = (d.groupby("customer_state").agg(
        pedidos=("order_id", "count"), receita=("valor_total", "sum"),
        dias_entrega=("dias_entrega", "median"), pct_atraso=("atrasado", "mean"),
        frete_medio=("valor_frete", "mean"), pct_frete=("pct_frete", "mean"),
        nota=("review_score", "mean")).reset_index())
    uf["pct_atraso"] *= 100
    uf["pct_frete"] *= 100
    uf["regiao"] = uf.customer_state.map(UF_REGIAO)
    m["estados"] = uf.sort_values("pedidos", ascending=False).round(2).to_dict("list")

    # Categorias
    cat = (items.groupby("categoria").agg(
        receita=("price", "sum"), itens=("order_item_id", "count"),
        preco_medio=("price", "mean"), nota=("review_score", "mean"),
        pct_atraso=("atrasado", "mean")).reset_index())
    cat["pct_atraso"] *= 100
    cat = cat[cat.itens >= 300].sort_values("receita", ascending=False)
    m["categorias"] = cat.round(2).to_dict("list")

    # Pagamentos
    p = orders[orders.order_status != "canceled"].dropna(subset=["payment_type"])
    p = p[p.payment_type != "not_defined"]
    pt = p.groupby("payment_type").agg(pedidos=("order_id", "count"), ticket=("valor_total", "mean")).reset_index()
    pt["tipo"] = pt.payment_type.map(PAGAMENTO_PT)
    pt["pct"] = pt.pedidos / pt.pedidos.sum() * 100
    m["pagamentos"] = pt.sort_values("pedidos", ascending=False)[["tipo", "pedidos", "pct", "ticket"]].round(2).to_dict("list")

    cc = p[p.payment_type == "credit_card"].copy()
    cc["parcelas"] = pd.cut(cc.payment_installments, [0, 1, 3, 6, 10, 24],
                            labels=["1x", "2–3x", "4–6x", "7–10x", "11x+"])
    par = cc.groupby("parcelas", observed=True).agg(pedidos=("order_id", "count"), ticket=("valor_total", "mean")).reset_index()
    par["parcelas"] = par.parcelas.astype(str)
    par["pct"] = par.pedidos / par.pedidos.sum() * 100
    m["parcelas"] = par.round(2).to_dict("list")

    # RFM
    r = rfm(orders)
    seg = r.groupby("segmento").agg(clientes=("R", "size"), receita=("monetario", "sum"),
                                    ticket=("monetario", "mean"), recencia=("recencia", "median")).reset_index()
    seg["pct_clientes"] = seg.clientes / seg.clientes.sum() * 100
    seg["pct_receita"] = seg.receita / seg.receita.sum() * 100
    m["rfm"] = seg.sort_values("receita", ascending=False).round(2).to_dict("list")

    freq = orders.groupby("customer_unique_id").order_id.nunique().clip(upper=4)
    fq = freq.value_counts().sort_index()
    m["frequencia"] = {"compras": ["1", "2", "3", "4+"], "clientes": fq.tolist(),
                       "pct": (fq / fq.sum() * 100).round(2).tolist()}

    # Regiões: comprador x vendedor (concentração em SP)
    m["regioes"] = (d.groupby("regiao").agg(pedidos=("order_id", "count"),
                                            dias_entrega=("dias_entrega", "median"),
                                            pct_atraso=("atrasado", "mean"),
                                            nota=("review_score", "mean"))
                    .assign(pct_atraso=lambda x: x.pct_atraso * 100)
                    .reset_index().round(2).to_dict("list"))
    return m


def to_native(o):
    if isinstance(o, dict):
        return {k: to_native(v) for k, v in o.items()}
    if isinstance(o, list):
        return [to_native(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 2)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def main():
    t = load_raw()
    orders = build_orders(t)
    items = build_items(t, orders)
    sellers_sp = (t["sellers"].seller_state == "SP").mean() * 100

    PROCESSED.mkdir(parents=True, exist_ok=True)
    orders.to_csv(PROCESSED / "pedidos.csv.gz", index=False, compression="gzip")

    metrics = compute_metrics(orders, items)
    metrics["pct_vendedores_sp"] = round(float(sellers_sp), 1)
    DOCS.mkdir(exist_ok=True)
    (DOCS / "data.json").write_text(json.dumps(to_native(metrics), ensure_ascii=False), encoding="utf-8")
    print(json.dumps(to_native(metrics)["kpis"], ensure_ascii=False, indent=2))
    return orders, items, metrics


if __name__ == "__main__":
    main()
