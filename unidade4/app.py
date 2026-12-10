from __future__ import annotations

import os

import streamlit as st

from rag_engine import DEFAULT_MODEL_NAME, GameCatalog
from recommendation_agent import GameRecommendationAgent

REPO_URL = "https://github.com/ThomasAugustoH/processamento-linguagem-natural"
AUTHORS = "Gabriel Ribas Cestari e Thomas Augusto Haskel"

EXAMPLE_QUERIES = [
    "Combate medieval difícil estilo souls",
    "Plataforma 2D desafiador indie",
    "A story-rich open-world RPG with exploration",
    "Jogo de terror psicológico com atmosfera sombria",
]


st.set_page_config(
    page_title="GameMatch — Recomendador Semântico de Jogos",
    page_icon="🎮",
    layout="wide",
)


def _read_server_api_key() -> str | None:
    env_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY", "")
        return str(secret_key).strip() or None
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_catalog() -> GameCatalog:
    return GameCatalog()


@st.cache_resource(show_spinner=False)
def load_agent() -> GameRecommendationAgent:
    return GameRecommendationAgent(api_key=_read_server_api_key())


def _select_example(example_text: str) -> None:
    st.session_state.query_input = example_text
    st.session_state.run_example_search = True


if "game_history" not in st.session_state:
    st.session_state.game_history = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "run_example_search" not in st.session_state:
    st.session_state.run_example_search = False


st.title("🎮 GameMatch — Recomendador Semântico de Jogos")
st.caption(
    f"Mostra Virtual de PLN (FURB — 2026/2) · **Autores:** {AUTHORS} · "
    f"[Repositório no GitHub]({REPO_URL})"
)
st.write(
    "Aplicação web interativa para descoberta e recomendação de jogos eletrônicos a partir de "
    "descrições em linguagem natural (português ou inglês), combinando **busca semântica com "
    "embeddings multilíngues locais**, **filtros estruturados (RAG)** e **explicações opcionais "
    "geradas por LLM (Google Gemini)** com validação estrita dos itens recuperados."
)

try:
    with st.spinner("Carregando o catálogo e o modelo de embeddings…"):
        catalog = load_catalog()
        agent = load_agent()
except Exception as exc:
    st.error(f"Não foi possível carregar o catálogo de jogos: {exc}")
    st.stop()


with st.sidebar:
    st.header("Filtros do catálogo")
    platform = st.selectbox("Plataforma", ["Todas"] + catalog.platforms)
    genre = st.selectbox("Tag / gênero", ["Todas"] + catalog.genres)
    min_rating = st.slider("Nota média mínima", 0.0, 5.0, 0.0, 0.5)
    year_from, year_to = st.slider(
        "Ano de lançamento",
        min_value=min(catalog.min_year, catalog.max_year),
        max_value=max(catalog.min_year, catalog.max_year),
        value=(min(catalog.min_year, catalog.max_year), max(catalog.min_year, catalog.max_year)),
    )
    top_k = st.slider("Quantidade de recomendações", 1, 5, 3)

    st.divider()
    st.header("Explicações com LLM (opcional)")
    user_api_key = st.text_input(
        "Chave API — Google Gemini",
        type="password",
        placeholder="Cole sua GOOGLE_API_KEY (opcional)",
        help=(
            "Fornecedor: Google (Gemini API). A chave é opcional, fica apenas na memória da "
            "sessão atual e nunca é salva. Sem chave, a busca semântica local continua funcionando."
        ),
    )

    if user_api_key.strip():
        st.success(f"Modo Agente ativo com chave informada ({agent.model_name}).")
    elif agent.has_server_key:
        st.success(f"Modo Agente ativo via configuração do servidor ({agent.model_name}).")
    else:
        st.info(
            "Modo **Busca Semântica Local** ativo. Informe uma chave da API Google Gemini acima "
            "caso deseje habilitar explicações personalizadas em JSON."
        )

    st.divider()
    st.caption(
        f"**Catálogo local:** {len(catalog.data)} jogos · {catalog.min_year}–{catalog.max_year} · "
        f"{len(catalog.genres)} tags · {len(catalog.platforms)} plataformas"
    )
    if st.button("Limpar histórico da sessão", use_container_width=True):
        st.session_state.game_history = []
        st.session_state.latest_result = None


def render_result(result: dict) -> None:
    st.markdown(f"**Busca:** {result['query']}")
    st.markdown(result["summary"])
    if result.get("notice"):
        st.info(result["notice"])
    if result.get("mode") == "agent":
        st.caption(
            f"Explicação analítica gerada por `{agent.model_name}` (Google Gemini API); "
            "recomendações restritas e validadas contra os jogos recuperados pelo RAG."
        )
    else:
        st.caption(
            "Explicação gerada localmente por decomposição vetorial e evidência por sentença "
            f"(`{DEFAULT_MODEL_NAME}`)."
        )

    if not result["recommendations"]:
        st.info("Tente descrever a busca de forma mais ampla ou remova alguns filtros do catálogo.")
        return

    for position, game in enumerate(result["recommendations"], start=1):
        with st.container(border=True):
            year = game.get("year") or "ano não informado"
            rating = game.get("rating", 0.0)
            pool_size = game.get("pool_size")
            rank = game.get("rank", position)
            playtime = game.get("playtime")

            st.subheader(f"{position}. {game['name']} ({year})")

            meta_bits = [
                f"Tags: {game.get('tags') or 'N/D'}",
                f"Nota: {rating:.1f}/5",
            ]
            if playtime:
                meta_bits.append(f"Duração: {playtime}")
            meta_bits.append(f"Similaridade: {game.get('similarity', 0.0):.3f}")
            if pool_size:
                meta_bits.append(f"Ranking: {rank}º de {pool_size} elegíveis")
            st.caption(" · ".join(meta_bits))

            st.markdown(f"**Por que foi escolhido:** {game.get('reason', '')}")

            match_points = game.get("match_points") or []
            if match_points:
                st.markdown("**Principais pontos de aderência:**")
                st.markdown("\n".join(f"- {point}" for point in match_points))

            matched_excerpt = game.get("matched_excerpt") or ""
            excerpt_score = game.get("matched_excerpt_score")
            if matched_excerpt:
                score_label = (
                    f" (similaridade da sentença: {excerpt_score:.3f})"
                    if excerpt_score is not None
                    else ""
                )
                st.markdown(f"**Evidência mais próxima na sinopse{score_label}:**")
                st.markdown(f"> *\"{matched_excerpt}\"*")

            tradeoffs = game.get("tradeoffs") or ""
            if tradeoffs:
                st.caption(f"**Ponto de atenção:** {tradeoffs}")

            with st.expander("Detalhes do catálogo e decomposição do score"):
                field_scores = game.get("field_scores") or {}
                if any(value is not None for value in field_scores.values()):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric(
                        "Sinopse",
                        f"{field_scores['description']:.3f}"
                        if field_scores.get("description") is not None
                        else "N/D",
                    )
                    c2.metric(
                        "Tags / gêneros",
                        f"{field_scores['tags']:.3f}"
                        if field_scores.get("tags") is not None
                        else "N/D",
                    )
                    c3.metric(
                        "Título / estúdio",
                        f"{field_scores['metadata']:.3f}"
                        if field_scores.get("metadata") is not None
                        else "N/D",
                    )
                    pool_median = game.get("pool_median_similarity")
                    delta_median = game.get("delta_from_median")
                    c4.metric(
                        "Score global",
                        f"{game.get('similarity', 0.0):.3f}",
                        delta=(
                            f"{delta_median:+.3f} vs. mediana ({pool_median:.3f})"
                            if pool_median is not None and delta_median is not None
                            else None
                        ),
                    )
                st.write(f"**Plataformas:** {game.get('platforms') or 'N/D'}")
                st.write(f"**Desenvolvedora / publicadora:** {game.get('developer') or 'N/D'}")
                st.write(f"**Tempo estimado de jogo:** {playtime or 'N/D'}")
                st.write(f"**Descrição completa (original):** {game.get('description') or 'Sem descrição no catálogo.'}")


tab_search, tab_methodology, tab_evaluation = st.tabs(
    [
        "🔍 Recomendador",
        "🧠 Metodologia e Técnicas de PLN",
        "📊 Avaliação, Exemplos e Limitações",
    ]
)

with tab_search:
    with st.expander("Como usar esta aplicação", expanded=False):
        st.markdown(
            """
1. **Descreva o jogo desejado** em português ou inglês (estilo, atmosfera, mecânicas ou tema) ou clique em um dos exemplos abaixo.
2. **Refine pelos filtros na barra lateral** (plataforma, tag/gênero, nota média mínima, ano de lançamento e quantidade de resultados).
3. **Interprete o score:** a *similaridade de cosseno* ordena a proximidade vetorial entre a busca e o documento do jogo (título, tags, descrição, desenvolvedora e plataformas); ela **não** representa uma probabilidade.
4. **LLM opcional:** a busca funciona integralmente sem chave de API. Se quiser explicações geradas por linguagem natural restritas ao catálogo recuperado, informe uma chave da **Google Gemini API** na barra lateral.
            """.strip()
        )

    st.markdown("**Exemplos rápidos de busca (clique para testar):**")
    example_cols = st.columns(len(EXAMPLE_QUERIES))
    for col, example in zip(example_cols, EXAMPLE_QUERIES):
        col.button(
            example,
            use_container_width=True,
            on_click=_select_example,
            args=(example,),
        )

    with st.form("game_search", clear_on_submit=False):
        query = st.text_input(
            "O que você procura?",
            key="query_input",
            placeholder="Ex.: RPG de mundo aberto com exploração ou A story-rich open-world RPG",
        )
        submitted = st.form_submit_button("Buscar jogos", type="primary")

    should_search = submitted or st.session_state.run_example_search
    st.session_state.run_example_search = False

    if should_search:
        active_query = st.session_state.query_input.strip()
        if not active_query:
            st.warning("Digite uma descrição para iniciar a busca.")
        else:
            previous_turns = st.session_state.game_history[-3:]
            with st.spinner("Buscando no catálogo e preparando as recomendações…"):
                candidates = catalog.search(
                    query=active_query,
                    top_k=top_k,
                    platform=None if platform == "Todas" else platform,
                    genre=None if genre == "Todas" else genre,
                    min_rating=min_rating,
                    year_from=year_from,
                    year_to=year_to,
                )
                result = agent.recommend(
                    active_query,
                    candidates,
                    history=previous_turns,
                    api_key=user_api_key,
                )

            st.session_state.latest_result = {"query": active_query, **result}
            st.session_state.game_history.append(
                {
                    "query": active_query,
                    "games": [game["name"] for game in result["recommendations"]],
                    "summary": result["summary"],
                }
            )

    if st.session_state.latest_result:
        st.subheader("Recomendações")
        render_result(st.session_state.latest_result)
    else:
        st.info(
            "Clique em um dos exemplos acima ou digite sua própria descrição para visualizar as recomendações."
        )

    if st.session_state.game_history:
        with st.expander("Buscas recentes nesta sessão"):
            for turn in reversed(st.session_state.game_history[-5:]):
                st.markdown(f"**{turn['query']}**")
                if turn["games"]:
                    st.caption(" · ".join(turn["games"]))
                else:
                    st.caption("Nenhum jogo correspondente")


with tab_methodology:
    st.subheader("Problema, Dados e Continuidade do Projeto")
    st.markdown(
        f"""
O **GameMatch** dá continuidade ao projeto iniciado na Unidade 1 (coleta e pré-processamento do catálogo do **Backloggd**) e aprofundado na Unidade 3 (clusterização com TF-IDF/K-Means, busca comparativa com BoW, TF-IDF, Word2Vec e `all-MiniLM-L6-v2`, e classificação multirrótulo de gêneros).

- **Problema investigado:** buscadores lexicais tradicionais dependem de coincidência exata de palavras e falham quando o usuário descreve a experiência em outro idioma (português sobre sinopses em inglês) ou por termos semânticos que não aparecem literalmente na descrição.
- **Base de dados (`jogos_nlp_completo.csv`):** **{len(catalog.data)} jogos** coletados do Backloggd, abrangendo lançamentos de **{catalog.min_year} a {catalog.max_year}**, **{len(catalog.genres)} tags/gêneros**, **{len(catalog.platforms)} plataformas** e nota média de **{catalog.data['Nota Média'].mean():.2f}/5** (intervalo {catalog.data['Nota Média'].min():.1f}–{catalog.data['Nota Média'].max():.1f}). Os textos originais em inglês e metadados são preservados integralmente, sem tradução manual.
        """.strip()
    )

    st.subheader("Arquitetura e Pipeline de PLN")
    st.markdown(
        f"""
1. **Representação enriquecida do catálogo:** cada jogo é serializado com `Title`, `Tags`, `Description`, `Developer` e `Platforms`.
2. **Embeddings multilíngues locais:** vetorização com `{DEFAULT_MODEL_NAME}` (384 dimensões, vetores normalizados em L2), com persistência em cache `.npy` vinculada ao hash SHA-256 do CSV e do modelo.
3. **Recuperação semântica + filtros estruturados (RAG):** a consulta do usuário é vetorizada no mesmo espaço multilíngue e ranqueada por produto interno (similaridade de cosseno), aplicando filtros de plataforma, tag/gênero, nota média mínima e faixa de anos.
4. **Agente de recomendação fundamentado (*grounded*):** os `top_k` candidatos recuperados e os últimos 3 turnos da sessão são enviados ao modelo **`{agent.model_name}`** (Google Gemini API via SDK `google-genai`, `temperature={agent.temperature}`, `max_output_tokens={agent.max_output_tokens}`, `response_mime_type="application/json"`).
5. **Validação estrita e fallback seguro:** a aplicação valida o JSON retornado, exige que todos os IDs pertençam estritamente aos candidatos recuperados (bloqueando alucinações de jogos fora do catálogo) e aplica fallback automático para a busca semântica quando não há chave API ou ocorre falha de resposta.
        """.strip()
    )

    st.subheader("Quadro de Técnicas Avançadas de PLN (Item 1)")
    st.markdown(
        """
| Tecnologia ou abordagem | Utilizada? | Aplicação ou justificativa |
| :--- | :---: | :--- |
| **LLMs e modelos de linguagem** | **Sim** | Modelo `gemini-3.1-flash-lite` (Google Gemini API, `temperature=0.2`, `max_output_tokens=2000`) para sintetizar justificativas aprofundadas (`reason`, `match_points` e `tradeoffs`) no mesmo idioma da consulta do usuário. |
| **Prompt engineering e saídas estruturadas** | **Sim** | Prompt com separação explícita entre instruções e dados (mitigando *prompt injection*), restrição estrita ao conjunto recuperado e saída JSON obrigatória (`response_mime_type="application/json"`) com justificativa detalhada, pontos de aderência e ressalvas, validada por schema em Python. |
| **RAG e recuperação de informações** | **Sim** | Recuperação densa com embeddings multilíngues (`paraphrase-multilingual-MiniLM-L12-v2`, 384d), similaridade de cosseno, filtros estruturados, decomposição vetorial por campo (sinopse, tags, título/estúdio) e extração da sentença mais próxima da sinopse como evidência. |
| **Agentes e integração com ferramentas** | **Sim** | Agente `GameRecommendationAgent` integrado ao motor `GameCatalog`, com memória curta de sessão (3 turnos), validação determinística de IDs e fallback automático para o modo de recuperação local. |
| **Modelos locais ou quantizados** | **Sim** | O encoder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` executa localmente em CPU com cache em disco (`.cache/`), garantindo funcionamento da busca sem dependência de API paga. |
| **Processamento multimodal (texto, imagem, áudio)** | **Não** | O catálogo coletado do Backloggd contém exclusivamente dados textuais e metadados tabulares; não há imagens de capa ou áudio indexados nesta etapa. |
| **Outras técnicas avançadas de PLN** | **Sim** | Busca semântica cross-língua (consultas em português recuperando sinopses originais em inglês) e pré-processamento/análises herdadas da Unidade 3 (TF-IDF, Word2Vec, classificação multirrótulo). |
        """.strip()
    )

    st.subheader("Restrições Técnicas, Custos e Dependências Externas")
    st.markdown(
        """
- **Busca semântica local:** gratuita e executada em CPU via `sentence-transformers` (requer download inicial dos pesos do Hugging Face no primeiro carregamento).
- **Explicações via LLM:** dependem da biblioteca `google-genai` e de uma chave `GOOGLE_API_KEY` (fornecedor **Google**). Eventuais custos ou limites de cota da API são de responsabilidade do titular da chave; nenhuma chave é embutida no código-fonte.
- **Privacidade e estado:** o histórico de buscas existe apenas na sessão do navegador (`st.session_state`) e a chave opcional digitada pelo usuário nunca é gravada em disco.
        """.strip()
    )


with tab_evaluation:
    st.subheader("Exemplos Verificados de Entradas e Saídas (Catálogo de 198 Jogos)")
    st.markdown(
        """
As consultas abaixo foram executadas diretamente sobre o índice local (`paraphrase-multilingual-MiniLM-L12-v2`, 198 jogos, sem filtros adicionais) para verificar o comportamento bilíngue (PT/EN) da recuperação semântica:

| Consulta de entrada | Top-3 recuperado (similaridade de cosseno) | Análise qualitativa |
| :--- | :--- | :--- |
| `Combate medieval difícil estilo souls` | 1. **Dark Souls** (0,399) · 2. **The Elder Scrolls V: Skyrim** (0,386) · 3. **Red Dead Redemption** (0,380) | A consulta em português encontrou *Dark Souls* em 1º e *Skyrim* em 2º mesmo com sinopses em inglês; o 3º item (*Red Dead*) evidencia queda de especificidade na cauda. |
| `Plataforma 2D desafiador indie` | 1. **Journey** (0,458) · 2. **Hollow Knight** (0,453) · 3. **Inside** (0,451) | Os 3 jogos possuem as tags `Indie` e `Platform`; *Hollow Knight* e *Inside* aderem bem ao estilo 2D, enquanto *Journey* é 3D (mostrando que o termo "2D" tem pouco peso frente a "indie/plataforma"). |
| `jogo de corrida divertido com amigos` | 1. **Fall Guys** (0,447) · 2. **Mario Kart 8 Deluxe** (0,430) · 3. **Among Us** (0,383) | Capturou tanto o eixo *corrida* (*Fall Guys*, *Mario Kart 8 Deluxe*) quanto o eixo *divertido com amigos* (*Among Us*), sem depender da palavra "racing". |
| `Jogo de terror psicológico com atmosfera sombria` | 1. **Dead by Daylight** (0,553) · 2. **Outlast** (0,518) · 3. **Half-Life 2** (0,500) | Recuperou dois títulos de horror (*Dead by Daylight* e *Outlast*), mas trouxe *Half-Life 2* em 3º pela atmosfera sombria e pela baixa quantidade de jogos puramente de terror na base. |
| `A story-rich open-world RPG with exploration` | 1. **Bloodborne** (0,627) · 2. **Borderlands 2** (0,616) · 3. **Inside** (0,608) | Recuperou RPGs em 1º e 2º (*Bloodborne*, *Borderlands 2*), porém *Inside* (3º) não é RPG de mundo aberto — resultado parcialmente ruidoso que ilustra a sensibilidade a descrições curtas. |
        """.strip()
    )

    st.subheader("Comparação com a Unidade 3 — Consulta `racing` (Top-5)")
    st.markdown(
        """
Na Unidade 3, avaliamos a consulta `"racing"` com BoW, TF-IDF, Word2Vec e `all-MiniLM-L6-v2` (apenas descrição). Abaixo, comparamos com a arquitetura atual da Unidade 4 (`paraphrase-multilingual-MiniLM-L12-v2` + metadados estruturados):

| Posição | Unidade 3 — TF-IDF (descrição) | Unidade 3 — `all-MiniLM-L6-v2` (descrição) | Unidade 4 — `paraphrase-multilingual-MiniLM-L12-v2` (texto + metadados) |
| :---: | :--- | :--- | :--- |
| **1º** | Mario Kart Wii (0,257; Racing) | Mario Kart DS (0,403; Racing) | Fall Guys (0,411; Indie, Platform, **Racing**) |
| **2º** | Mario Kart DS (0,208; Racing) | Mario Kart Wii (0,345; Racing) | Mario Kart DS (0,389; Arcade, **Racing**) |
| **3º** | Fortnite (0,170; Shooter — falso positivo) | Rocket League (0,325; Racing) | Mario Kart 8 Deluxe (0,349; Arcade, **Racing**) |
| **4º** | GTA V (0,143; Adventure) | Fall Guys (0,279; Racing) | Mario Kart Wii (0,335; **Racing**) |
| **5º** | Rocket League (0,139; Racing) | GTA V (0,276; Adventure) | Battlefield 1 (0,332; Shooter — falso positivo) |

**O que melhorou e o que não melhorou:** a Unidade 4 eliminou o falso positivo lexical *Fortnite* (presente em BoW/TF-IDF/Word2Vec por citar "Rocket Racing") e colocou **4/4 títulos com a tag `Racing` nas 4 primeiras posições** (incluindo *Mario Kart 8 Deluxe*, ausente no Top-5 do MiniLM da Unidade 3), além de viabilizar consultas em português. Em contrapartida, *Rocket League* saiu do Top-5 e o 5º lugar trouxe *Battlefield 1* (ruído), mostrando que a inclusão de múltiplos campos no embedding pode diluir sinais específicos quando há poucos jogos da categoria no catálogo.
        """.strip()
    )

    st.subheader("Avaliação Crítica dos Resultados (Seção 3)")
    st.markdown(
        """
1. **Em que medida os objetivos inicialmente propostos foram alcançados?**  
   Foram alcançados em nível de protótipo funcional: a base coletada na Unidade 1 (198 jogos do Backloggd) foi transformada em um recomendador interativo com busca semântica bilíngue, filtros estruturados e explicações fundamentadas por LLM, superando o bloqueio de API (erro 401 no Jev) ocorrido na Unidade 3.

2. **Quais técnicas apresentaram resultados mais adequados ao problema investigado?**  
   Os **embeddings densos multilíngues** (`paraphrase-multilingual-MiniLM-L12-v2`) combinados com **filtros estruturados** foram a técnica mais eficaz para o problema de recomendação, pois capturam sinonímia e consultas em português sem exigir tradução manual, enquanto os filtros garantem precisão rígida em plataforma, gênero, nota e ano.

3. **As técnicas avançadas e os LLMs trouxeram melhorias ou novas possibilidades? Quais?**  
   Sim: (i) busca cross-língua PT→EN; (ii) explicações personalizadas conectando a intenção da consulta aos atributos reais do jogo; (iii) continuidade conversacional nos últimos 3 turnos; e (iv) saída JSON validada com *grounding* estrito, impedindo que o LLM invente jogos ou notas inexistentes no catálogo.

4. **Quais são as principais limitações técnicas e metodológicas?**  
   - **Tamanho reduzido do catálogo (198 jogos):** em nichos específicos (ex.: terror psicológico ou corrida pura), há poucos títulos aderentes, gerando falsos positivos nas posições finais do Top-k.  
   - **Viés de sinopses curtas e descritivas:** descrições promocionais variam em tamanho e nem sempre explicitam mecânicas (como "2D" ou "mundo aberto").  
   - **Dependência externa para o modo agente:** o modo com explicações em linguagem natural exige `GOOGLE_API_KEY` ativa e está sujeito a latência e limites de cota da API.  
   - **Ausência de benchmark anotado com relevância humana:** a avaliação permanece qualitativa e comparativa sobre consultas selecionadas.

5. **Como a qualidade dos resultados foi verificada?**  
   Por meio de: (i) comparação controlada com a consulta `"racing"` da Unidade 3; (ii) bateria de consultas bilíngues (português e inglês) inspecionando aderência de tags, descrição e posição no ranking (tabela acima); e (iii) testes determinísticos da validação de schema/IDs e do fallback automático do agente quando a API está ausente ou retorna JSON inválido.

6. **Quais aprimoramentos poderiam ser realizados futuramente?**  
   Ampliar a coleta do Backloggd para milhares de jogos; incorporar **resenhas de jogadores** (viabilizando análise de sentimento e busca por percepção de dificuldade/qualidade); adotar **busca híbrida (BM25 + embeddings com Reciprocal Rank Fusion)** e re-ranking por cross-encoder; e construir um conjunto de validação com julgamentos de relevância para medir `Precision@k` e `nDCG@k`.
        """.strip()
    )

    st.subheader("Uso Auxiliar de IA Generativa")
    st.caption(
        "Conforme as instruções da disciplina: ferramentas de IA generativa (como OpenAI Codex e "
        "Google Antigravity / Gemini) foram usadas de forma auxiliar na estruturação do código "
        "Streamlit, revisão da arquitetura de validação JSON do agente e organização da "
        "documentação; todos os dados, execuções de busca e análises críticas foram verificados "
        "diretamente sobre o catálogo e o código do repositório."
    )
