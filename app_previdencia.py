"""
================================================================================
Simulador de Renda da Previdência — Mirella
================================================================================
Calculadora interativa para orientação financeira (Atendimento 2).

Permite:
  - visualizar os planos VGBL atuais e suas características;
  - escolher QUANDO cada grupo de capital converte em renda (datas de maturidade);
  - definir QUE FRAÇÃO do capital entra em cada data (antecipação parcial);
  - escolher a estratégia de retirada (perpetuidade real, nominal, prazo certo);
  - ver a renda mensal, a evolução do capital e tabelas detalhadas.

Todos os resultados são LÍQUIDOS (taxa de administração + imposto regressivo),
DEFLACIONADOS (poder de compra de hoje) e com rendimento IPCA + 5% (bruto).

Para rodar:
    pip install streamlit matplotlib numpy
    streamlit run app_previdencia.py
================================================================================
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# ==============================================================================
# CONSTANTES E DADOS DOS PLANOS
# ==============================================================================
HOJE = 2026
IDADE_HOJE = 58
ANO_NASCIMENTO = 1968

# Planos VGBL reais da Mirella (dos certificados, jul/2026)
PLANOS = [
    # nome, saldo, taxa_adm, regime, tempo_aporte_anos, natureza
    dict(nome="Itaú High Yield II (A)", saldo=562_100, taxa=0.0060,
         regime="Regressiva", aporte=2, grupo="I",
         natureza="Crédito privado · CDI"),
    dict(nome="Itaú High Yield II (B)", saldo=344_300, taxa=0.0060,
         regime="Progressiva", aporte=2, grupo="II",
         natureza="Crédito privado · CDI"),
    dict(nome="Flexprev Sinfonia", saldo=250_000, taxa=0.0060,
         regime="Regressiva", aporte=2, grupo="I",
         natureza="Crédito privado · CDI + perf. 20% s/ CDI"),
    dict(nome="Absolute Atenas", saldo=152_000, taxa=0.0098,
         regime="Progressiva", aporte=2, grupo="II",
         natureza="Renda fixa · crédito privado"),
    dict(nome="Person Absolute", saldo=31_900, taxa=0.0200,
         regime="Regressiva", aporte=5, grupo="I",
         natureza="Multimercado"),
]
CAPITAL_TOTAL = sum(p["saldo"] for p in PLANOS)

# Paleta (alto contraste, acessível)
POS = "#009E73"   # A - perpetuidade real
VM  = "#D55E00"   # B - perpetuidade nominal
AZ  = "#0072B2"   # C - prazo certo
INK = "#1A1A1A"
GRID = "#D8D8D2"
TXT = "#55554F"


# ==============================================================================
# MOTOR DE CÁLCULO (validado no Atendimento 2)
# ==============================================================================
def tabela_regressiva(anos_aporte):
    """Alíquota regressiva conforme o tempo decorrido do aporte."""
    for lim, aliq in [(2, .35), (4, .30), (6, .25), (8, .20), (10, .15)]:
        if anos_aporte < lim:
            return aliq
    return 0.10


def taxa_media_ponderada(planos):
    total = sum(p["saldo"] for p in planos)
    return sum(p["saldo"] / total * p["taxa"] for p in planos)


class BlocoCapital:
    """Um bloco de capital que converte em renda numa data escolhida."""

    def __init__(self, capital_hoje, ano_conversao, taxa_adm,
                 aporte_hoje, juro_real, ipca, prop_rend_hoje):
        self.cap0 = capital_hoje
        self.ano_conv = ano_conversao
        self.taxa = taxa_adm
        self.aporte_hoje = aporte_hoje
        self.ipca = ipca
        self.prop_rend0 = prop_rend_hoje
        # taxas líquidas de administração
        self.jreal_liq = (1 + juro_real) / (1 + taxa_adm) - 1
        self.jnom_liq = (1 + self.jreal_liq) * (1 + ipca) - 1
        self.m_real = (1 + self.jreal_liq) ** (1 / 12) - 1
        self.m_nom = (1 + self.jnom_liq) ** (1 / 12) - 1
        self.princ = capital_hoje * (1 - prop_rend_hoje)

    @property
    def cap_real_conv(self):
        """Capital em poder de compra de hoje, na data de conversão."""
        return self.cap0 * (1 + self.jreal_liq) ** (self.ano_conv - HOJE)

    @property
    def cap_nom_conv(self):
        return self.cap0 * (1 + self.jnom_liq) ** (self.ano_conv - HOJE)

    @property
    def prop_rend_conv(self):
        if self.cap_real_conv <= 0:
            return 0.0
        return max(0.0, 1 - self.princ / self.cap_real_conv)

    def aliquota(self, ano):
        return tabela_regressiva(self.aporte_hoje + (ano - HOJE))

    def renda_liquida(self, ano, estrategia, prazo=20):
        """Renda mensal líquida (poder de compra de hoje) no ano dado."""
        if ano < self.ano_conv:
            return 0.0
        al = self.aliquota(ano)
        frac = self.prop_rend_conv

        if estrategia == "A":  # perpetuidade real
            bruto = self.cap_real_conv * self.m_real
            return bruto - bruto * frac * al

        if estrategia == "B":  # perpetuidade nominal (deflacionada)
            bruto_nom = self.cap_nom_conv * self.m_nom
            defl = (1 + self.ipca) ** (ano - self.ano_conv) \
                * (1 + self.ipca) ** (self.ano_conv - HOJE)
            bruto = bruto_nom / defl
            return bruto - bruto * frac * al

        if estrategia == "C":  # renda por prazo certo
            if ano >= self.ano_conv + prazo:
                return 0.0
            pmt = self.cap_real_conv * self.m_real \
                / (1 - (1 + self.m_real) ** (-12 * prazo))
            return pmt - pmt * frac * al

        return 0.0

    def capital_restante(self, ano, estrategia, prazo=20):
        """Capital acumulado (poder de compra de hoje) no ano dado."""
        if ano < self.ano_conv:
            # ainda acumulando
            return self.cap0 * (1 + self.jreal_liq) ** (ano - HOJE)
        if estrategia in ("A", "B"):
            # perpetuidade: capital preservado (real em A; nominal deflacionado em B)
            if estrategia == "A":
                return self.cap_real_conv
            else:
                return self.cap_nom_conv / (1 + self.ipca) ** (ano - HOJE)
        if estrategia == "C":
            # prazo certo: capital decresce até zerar
            if ano >= self.ano_conv + prazo:
                return 0.0
            meses_restantes = (self.ano_conv + prazo - ano) * 12
            pmt = self.cap_real_conv * self.m_real \
                / (1 - (1 + self.m_real) ** (-12 * prazo))
            return pmt * (1 - (1 + self.m_real) ** (-meses_restantes)) / self.m_real
        return 0.0

    def detalhe(self, ano, estrategia, juro_real_bruto, prazo=20):
        """Decomposição: bruto, taxa, base tributável, imposto, líquido."""
        if ano < self.ano_conv or (estrategia == "C" and ano >= self.ano_conv + prazo):
            return dict(bruto=0, taxa=0, base=0, imposto=0, liquido=0)
        al = self.aliquota(ano)
        frac = self.prop_rend_conv
        m_real_bruto = (1 + juro_real_bruto) ** (1 / 12) - 1
        cap_bruto = self.cap0 * (1 + juro_real_bruto) ** (self.ano_conv - HOJE)

        if estrategia == "A":
            bruto = cap_bruto * m_real_bruto
            liq_taxa = self.cap_real_conv * self.m_real
        elif estrategia == "B":
            m_nom_bruto = (1 + (1 + juro_real_bruto) * (1 + self.ipca) - 1) ** (1/12) - 1
            defl = (1 + self.ipca) ** (ano - HOJE)
            bruto = cap_bruto * ((1+self.ipca)**(self.ano_conv-HOJE)) * m_nom_bruto / defl
            liq_taxa = self.renda_liquida(ano, "B", prazo) + \
                (self.cap_nom_conv * self.m_nom /
                 ((1+self.ipca)**(ano-self.ano_conv)*(1+self.ipca)**(self.ano_conv-HOJE))) * frac * al
        else:  # C
            bruto = cap_bruto * m_real_bruto / (1 - (1 + m_real_bruto) ** (-12 * prazo))
            liq_taxa = self.cap_real_conv * self.m_real / (1 - (1 + self.m_real) ** (-12 * prazo))

        taxa = bruto - liq_taxa
        base = liq_taxa * frac
        imposto = base * al
        liquido = liq_taxa - imposto
        return dict(bruto=bruto, taxa=taxa, base=base, imposto=imposto, liquido=liquido)


# ==============================================================================
# INTERFACE STREAMLIT
# ==============================================================================
st.set_page_config(page_title="Simulador de Previdência — Mirella",
                   page_icon="📊", layout="wide")

st.title("Simulador de Renda da Previdência")
st.caption("Orientação financeira · Atendimento 2 · valores líquidos, deflacionados, "
           "com rendimento IPCA + 5% (bruto)")

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("Parâmetros")

    st.subheader("Rendimento e custos")
    juro_real_pct = st.slider(
        "Juro real bruto (% ao ano)", 3.0, 8.0, 5.0, 0.25,
        help="Rendimento acima da inflação, antes de taxas e impostos. "
             "Padrão: IPCA + 5% (conservador).")
    ipca_pct = st.slider(
        "IPCA anual (%)", 3.0, 8.0, 4.64, 0.1,
        help="Inflação usada para deflacionar e para corrigir a renda.")
    usar_taxa_real = st.checkbox(
        "Usar taxa de administração real de cada plano", value=True,
        help="Se marcado, usa a taxa real de cada plano (média 0,676%). "
             "Se desmarcado, usa uma taxa única para todos.")
    if not usar_taxa_real:
        taxa_unica_pct = st.slider("Taxa de administração única (%)",
                                   0.0, 2.0, 0.676, 0.05)

    st.subheader("Estratégia de retirada")
    estrategia = st.radio(
        "Como retirar a renda",
        ["A — Perpetuidade real", "B — Perpetuidade nominal", "C — Renda por prazo certo"],
        help="A: saca só o juro real, capital preservado para sempre. "
             "B: saca o rendimento nominal, capital derrete em poder de compra. "
             "C: renda por prazo fixo que esgota o capital.")
    estrat_cod = estrategia[0]

    prazo = 20
    if estrat_cod == "C":
        prazo = st.slider("Prazo da renda (anos)", 10, 35, 20, 1)

    st.subheader("Quando converter em renda")
    st.caption("Divida o capital em dois momentos de conversão.")
    ano_grupo1 = st.slider(
        "Data da 1ª conversão", HOJE, 2050, 2033, 1,
        help="Ano em que a primeira parte do capital vira renda.")
    frac_antecipa = st.slider(
        "% do capital que entra na 1ª conversão", 0, 100, 63, 1,
        help="O restante entra na 2ª conversão, mais à frente.") / 100
    ano_grupo2 = st.slider(
        "Data da 2ª conversão", ano_grupo1, 2055, max(2048, ano_grupo1), 1,
        help="Ano em que o restante do capital vira renda.")

    st.divider()
    st.caption(f"Capital total hoje: **R$ {CAPITAL_TOTAL:,.0f}**".replace(",", "."))
    st.caption(f"Idade em {ano_grupo1}: **{IDADE_HOJE + (ano_grupo1-HOJE)} anos** · "
               f"em {ano_grupo2}: **{IDADE_HOJE + (ano_grupo2-HOJE)} anos**")

# ------------------------------------------------------------------ PARÂMETROS
juro_real = juro_real_pct / 100
ipca = ipca_pct / 100
prop_rend_hoje = 0.25  # estimativa dos dados

# taxa média (real ou única)
if usar_taxa_real:
    taxa_efetiva = taxa_media_ponderada(PLANOS)
else:
    taxa_efetiva = taxa_unica_pct / 100

# ------------------------------------------------------------------ MONTA BLOCOS
cap_g1 = CAPITAL_TOTAL * frac_antecipa
cap_g2 = CAPITAL_TOTAL * (1 - frac_antecipa)

blocos = []
if cap_g1 > 0:
    blocos.append(BlocoCapital(cap_g1, ano_grupo1, taxa_efetiva,
                               2, juro_real, ipca, prop_rend_hoje))
if cap_g2 > 0 and ano_grupo2 > ano_grupo1:
    blocos.append(BlocoCapital(cap_g2, ano_grupo2, taxa_efetiva,
                               2, juro_real, ipca, prop_rend_hoje))
elif cap_g2 > 0:
    # se as datas coincidem, junta tudo na primeira
    blocos.append(BlocoCapital(cap_g2, ano_grupo1, taxa_efetiva,
                               2, juro_real, ipca, prop_rend_hoje))

anos = np.arange(HOJE, 2076)

def serie_renda(estrat):
    return np.array([sum(b.renda_liquida(Y, estrat, prazo) for b in blocos) for Y in anos])

def serie_capital(estrat):
    return np.array([sum(b.capital_restante(Y, estrat, prazo) for b in blocos) for Y in anos])

renda = serie_renda(estrat_cod)
capital = serie_capital(estrat_cod)

# ==============================================================================
# ABA DE PLANOS + RESULTADOS
# ==============================================================================
tab_result, tab_planos, tab_tabela = st.tabs(
    ["📈 Resultados", "🗂️ Planos atuais", "📋 Tabela detalhada"])

# ------------------------------------------------------------------ PLANOS
with tab_planos:
    st.subheader("Planos VGBL da Mirella hoje")
    st.caption(f"Beneficiário: João Pedro (filho) · 100% em todos os planos · "
               f"Total: R$ {CAPITAL_TOTAL:,.0f}".replace(",", "."))
    df_planos = pd.DataFrame([
        dict(Plano=p["nome"],
             Saldo=f"R$ {p['saldo']:,.0f}".replace(",", "."),
             **{"Taxa adm": f"{p['taxa']*100:.2f}%"},
             Regime=p["regime"],
             Grupo=p["grupo"],
             Natureza=p["natureza"])
        for p in PLANOS
    ])
    st.dataframe(df_planos, hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Taxa de administração média (ponderada)",
                  f"{taxa_media_ponderada(PLANOS)*100:.3f}%")
    with c2:
        st.metric("Juro real líquido de taxa",
                  f"{((1+juro_real)/(1+taxa_efetiva)-1)*100:.2f}%")

    st.info("**Grupo I** = planos que se pretende converter primeiro · "
            "**Grupo II** = conversão posterior. Nas simulações, você escolhe as datas.")

    with st.expander("Entenda as taxas de administração"):
        st.markdown("""
        A **taxa de administração** é fixa, cobrada **diariamente** (embora divulgada como anual)
        sobre o **patrimônio total** — já vem descontada da cota. A **taxa de performance**
        (só o Sinfonia tem) é condicional: 20% sobre o que exceder o CDI.

        A taxa média ponderada da carteira é **0,676%** — quatro dos cinco planos cobram
        abaixo de 1%. Só o Person cobra 2%, mas pesa pouco (2,4% do total).
        """)

# ------------------------------------------------------------------ RESULTADOS
with tab_result:
    # métricas-chave
    renda_g1 = renda[list(anos).index(ano_grupo1)] if ano_grupo1 in anos else 0
    idx_g2 = list(anos).index(ano_grupo2) if ano_grupo2 in anos else -1
    renda_g2 = renda[idx_g2] if idx_g2 >= 0 else 0

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Renda em {ano_grupo1}", f"R$ {renda_g1:,.0f}".replace(",", "."),
              help="Renda mensal líquida quando a 1ª conversão começa.")
    c2.metric(f"Renda em {ano_grupo2}", f"R$ {renda_g2:,.0f}".replace(",", "."),
              delta=f"{(renda_g2/renda_g1-1)*100:+.0f}%" if renda_g1 > 0 else None,
              help="Renda quando a 2ª conversão entra.")
    cap_final = capital[-1]
    c3.metric("Capital preservado (2075)", f"R$ {cap_final:,.0f}".replace(",", "."),
              help="Patrimônio restante ao fim do horizonte (transmitido ao beneficiário).")

    # gráfico 1: renda mensal
    st.subheader("Renda mensal líquida ao longo do tempo")
    cor = {"A": POS, "B": VM, "C": AZ}[estrat_cod]
    fig1, ax1 = plt.subplots(figsize=(11, 4))
    for xv in (ano_grupo1, ano_grupo2):
        ax1.axvline(xv, color=GRID, lw=1, ls=(0, (4, 4)), zorder=0)
    ax1.plot(anos, renda, color=cor, lw=3, solid_capstyle="round")
    ax1.fill_between(anos, renda, color=cor, alpha=0.08)
    ax1.set_ylabel("R$ de hoje / mês", color=TXT)
    ax1.set_xlabel("ano", color=TXT)
    ax1.grid(axis="y", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax1.set_xlim(HOJE, 2075)
    ax1.annotate(f"1ª conversão\n{ano_grupo1}", xy=(ano_grupo1, ax1.get_ylim()[1]*0.9),
                 fontsize=8, color=TXT, ha="center")
    if ano_grupo2 > ano_grupo1:
        ax1.annotate(f"2ª conversão\n{ano_grupo2}", xy=(ano_grupo2, ax1.get_ylim()[1]*0.9),
                     fontsize=8, color=TXT, ha="center")
    st.pyplot(fig1)

    # gráfico 2: evolução do capital
    st.subheader("Capital (poder de compra de hoje)")
    fig2, ax2 = plt.subplots(figsize=(11, 3.4))
    for xv in (ano_grupo1, ano_grupo2):
        ax2.axvline(xv, color=GRID, lw=1, ls=(0, (4, 4)), zorder=0)
    ax2.plot(anos, capital, color=INK, lw=2.5, solid_capstyle="round")
    ax2.fill_between(anos, capital, color=INK, alpha=0.05)
    ax2.set_ylabel("R$ de hoje", color=TXT)
    ax2.set_xlabel("ano", color=TXT)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v/1000:,.0f}k".replace(",", ".")))
    ax2.set_xlim(HOJE, 2075)
    st.pyplot(fig2)

    # comparação das três estratégias
    with st.expander("Comparar as três estratégias lado a lado"):
        fig3, ax3 = plt.subplots(figsize=(11, 3.8))
        for xv in (ano_grupo1, ano_grupo2):
            ax3.axvline(xv, color=GRID, lw=1, ls=(0, (4, 4)), zorder=0)
        ax3.plot(anos, serie_renda("A"), color=POS, lw=2.5, label="A — perpétua real")
        ax3.plot(anos, serie_renda("B"), color=VM, lw=2.2, label="B — perpétua nominal")
        ax3.plot(anos, serie_renda("C"), color=AZ, lw=2, label="C — prazo certo")
        ax3.set_ylabel("R$ de hoje / mês", color=TXT)
        ax3.grid(axis="y", color=GRID, lw=0.8)
        ax3.set_axisbelow(True)
        for s in ("top", "right"):
            ax3.spines[s].set_visible(False)
        ax3.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v:,.0f}".replace(",", ".")))
        ax3.set_xlim(HOJE, 2075)
        ax3.legend(frameon=False, fontsize=9)
        st.pyplot(fig3)

# ------------------------------------------------------------------ TABELA
with tab_tabela:
    st.subheader("Decomposição ano a ano")
    st.caption("Bruto → menos taxa de administração → base tributável (fração de "
               "rendimento) → menos imposto → líquido. Valores mensais em R$ de hoje.")

    anos_tabela = st.multiselect(
        "Anos a exibir",
        options=list(range(HOJE, 2076)),
        default=[ano_grupo1, ano_grupo1+5, ano_grupo2, ano_grupo2+5,
                 ano_grupo2+20] if ano_grupo2 > ano_grupo1 else
                [ano_grupo1, ano_grupo1+5, ano_grupo1+10, ano_grupo1+20])

    linhas = []
    for Y in sorted(anos_tabela):
        d = dict(bruto=0, taxa=0, base=0, imposto=0, liquido=0)
        for b in blocos:
            db = b.detalhe(Y, estrat_cod, juro_real, prazo)
            for k in d:
                d[k] += db[k]
        linhas.append(dict(
            Ano=Y,
            Idade=IDADE_HOJE + (Y - HOJE),
            Bruto=f"R$ {d['bruto']:,.0f}".replace(",", "."),
            **{"Taxa adm": f"−R$ {d['taxa']:,.0f}".replace(",", ".")},
            **{"Base tribut.": f"R$ {d['base']:,.0f}".replace(",", ".")},
            Imposto=f"−R$ {d['imposto']:,.0f}".replace(",", "."),
            Líquido=f"R$ {d['liquido']:,.0f}".replace(",", ".")))

    if linhas:
        st.dataframe(pd.DataFrame(linhas), hide_index=True, use_container_width=True)

    st.caption(f"Estratégia: **{estrategia}** · taxa de adm efetiva: "
               f"**{taxa_efetiva*100:.3f}%** · juro real líquido: "
               f"**{((1+juro_real)/(1+taxa_efetiva)-1)*100:.2f}%**")

    # download CSV
    if linhas:
        csv = pd.DataFrame(linhas).to_csv(index=False).encode("utf-8")
        st.download_button("Baixar tabela (CSV)", csv,
                           "simulacao_previdencia.csv", "text/csv")

# ------------------------------------------------------------------ RODAPÉ
st.divider()
st.caption("⚠️ Valores brutos supõem IPCA + juro real constantes; na realidade oscilam. "
           "O regime progressivo (não simulado) pode ser mais vantajoso se a renda "
           "tributável total for baixa. PGBL fora por falta da data de concessão. "
           "A taxa de performance do Sinfonia não está incluída.")

