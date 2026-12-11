# GameMatch — Recomendador Semântico de Jogos (Unidade 4)

**Mostra Virtual de PLN — Processamento de Linguagem Natural (FURB, 2026/2)**  
**Modalidade escolhida:** Modalidade B — Aplicação web funcional  
**Autores:** Gabriel Ribas Cestari e Thomas Augusto Haskel  
**Repositório:** https://github.com/ThomasAugustoH/processamento-linguagem-natural  
**Link público da aplicação:** https://gamematch-pln.streamlit.app/

**Palavras-chave:** Recomendação de Jogos · RAG · Busca Semântica

![GameMatch — Tela da aplicação web](miniatura_gamematch.png)

---

## Resumo

O **GameMatch** é uma aplicação web interativa de recomendação de jogos eletrônicos construída sobre uma base expandida de **1.000 jogos** coletados da plataforma **Backloggd** (`jogos_nlp_completo_1000.csv`, evoluindo o recorte inicial de 198 jogos da Unidade 3 em `jogos_nlp_completo_200.csv`, abrangendo lançamentos de 1980 a 2027, 22 tags/gêneros, 68 plataformas e nota média de 3,70/5 entre 999 títulos avaliados). Os textos originais em inglês e metadados do catálogo são preservados sem tradução manual e indexados localmente com embeddings densos multilíngues (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensões), permitindo consultas em português ou inglês combinadas a filtros estruturados (plataforma, tag/gênero, nota média mínima e faixa de anos), decomposição vetorial por campo e extração da sentença mais próxima da sinopse como evidência. Sobre os títulos recuperados pelo RAG, um agente opcional baseado no modelo **Google Gemini (`gemini-3.1-flash-lite`)** gera justificativas analíticas em JSON estruturado (`reason`, `match_points` e `tradeoffs`) com validação estrita de IDs contra o catálogo (prevenindo alucinações) e fallback automático para a explicação fundamentada local quando nenhuma chave de API é informada. Em comparação à Unidade 3, o pipeline bilíngue sobre 1.000 jogos elevou a consulta `racing` de 3/5–4/5 para **5/5 títulos puros de corrida (100% no Top-5)** e eliminou falsos positivos em consultas de terror e RPG.

---

## 1. Aplicação de Técnicas Avançadas de PLN

| Tecnologia ou abordagem | Utilizada? | Aplicação ou justificativa |
| :--- | :---: | :--- |
| **LLMs e modelos de linguagem** | **Sim** | Uso do modelo `gemini-3.1-flash-lite` via **Google Gemini API** (`google-genai`), com `temperature=0.2`, `max_output_tokens=2000` e `response_mime_type="application/json"`, para redigir explicações aprofundadas (`reason`, `match_points` e `tradeoffs`) no mesmo idioma da consulta do usuário. |
| **Prompt engineering e saídas estruturadas** | **Sim** | Prompt projetado com separação explícita entre instruções e dados do catálogo (reduzindo risco de *prompt injection*), restrição exclusiva aos candidatos recuperados e saída em JSON estruturado validada por schema em Python (`_validate`). |
| **RAG e recuperação de informações** | **Sim** | Indexação densa local com `paraphrase-multilingual-MiniLM-L12-v2` (vetores normalizados L2 de 384 dimensões em `.cache/`), similaridade de cosseno, pré-filtragem estruturada, decomposição vetorial por campo (sinopse, tags e título/estúdio) e extração da sentença mais próxima da sinopse como evidência textual. |
| **Agentes e integração com ferramentas** | **Sim** | Classe `GameRecommendationAgent` acoplada ao motor `GameCatalog`, com memória curta dos últimos 3 turnos da sessão, validação determinística dos IDs recomendados e fallback seguro para a busca semântica local. |
| **Modelos locais ou quantizados** | **Sim** | O modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2` roda localmente em CPU com cache `.npy` baseado no hash SHA-256 do catálogo e do modelo, mantendo o aplicativo funcional mesmo sem acesso a APIs externas. |
| **Processamento multimodal (texto, imagem, áudio)** | **Não** | A base coletada do Backloggd contém exclusivamente sinopses textuais e metadados tabulares; não foram coletadas imagens de capa ou faixas de áudio. |
| **Outras técnicas avançadas de PLN** | **Sim** | Recuperação semântica cross-língua (consultas em português sobre sinopses em inglês) integrada à continuidade dos experimentos de pré-processamento, TF-IDF, Word2Vec e classificação multirrótulo da Unidade 3. |

---

## 2. Chave de API e Configurações do LLM

- **É necessário informar chave de API?** **Não (opcional).** Sem chave de API, a aplicação funciona integralmente no modo **Busca Semântica Local** (embeddings multilíngues + filtros estruturados + decomposição por campo e sentença-evidência).
- **Fornecedor do LLM opcional:** **Google (Google Gemini API)** — chave `GOOGLE_API_KEY`.
- **Modelo e parâmetros:** `gemini-3.1-flash-lite`, acesso via **API** (`google-genai`), `temperature=0.2`, `max_output_tokens=2000`, `response_mime_type="application/json"`.
- **Formas de configurar a chave (nunca no código-fonte):**
  1. Diretamente na **barra lateral da interface web** (mantida apenas na memória da sessão atual);
  2. Via variável de ambiente `GOOGLE_API_KEY` antes de iniciar o Streamlit;
  3. Via `st.secrets["GOOGLE_API_KEY"]` em ambientes de deploy como o Streamlit Community Cloud.

---

## 3. Resultados, Exemplos e Comparação com a Unidade 3

### Exemplos verificados de entradas e saídas (1.000 jogos, sem filtros)

| Consulta | Top-3 recuperado (similaridade de cosseno) | Observação |
| :--- | :--- | :--- |
| `Jogo de terror psicológico com atmosfera sombria` | 1. **The Evil Within** (0,634) · 2. **Five Nights at Freddy's 4** (0,556) · 3. **Dead by Daylight** (0,553) | Evolução direta sobre a base de 198 jogos (que trazia *Half-Life 2* em 3º): todos os 3 resultados são títulos de horror. |
| `A story-rich open-world RPG with exploration` | 1. **Omori** (0,661) · 2. **Dragon's Dogma: Dark Arisen** (0,635) · 3. **Bloodborne** (0,627) | Todos os 3 resultados são `Adventure, RPG`, eliminando o falso positivo *Inside* da base anterior. |
| `Combate medieval difícil estilo souls` | 1. **Bloodstained: Ritual of the Night** (0,552) · 2. **Kingdom Come: Deliverance II** (0,466) · 3. **Hellblade: Senua's Sacrifice** (0,465) | Elevou os scores e trouxe combate medieval/sombrio (*Kingdom Come II*, *Hellblade*), mas tirou *Dark Souls* do Top-3 pela diferença de extensão das sinopses. |
| `Plataforma 2D desafiador indie` | 1. **Geometry Dash** (0,490) · 2. **Deltarune** (0,460) · 3. **Journey** (0,458) | *Geometry Dash* acerta plataforma 2D indie desafiador; *Deltarune* (RPG 2D) e *Journey* (3D) mostram competição entre o termo "indie" e a restrição 2D. |
| `jogo de corrida divertido com amigos` | 1. **SpeedRunners** (0,537) · 2. **Golf With Your Friends** (0,522) · 3. **Happy Wheels** (0,477) | Recuperou corrida multiplayer competitiva (*SpeedRunners*) e jogo social com amigos (*Golf With Your Friends*). |

### Comparação Unidade 3 vs. Unidade 4 — Consulta `racing` (Top-5)

| Posição | Unidade 3 — TF-IDF (198 jogos) | Unidade 3 — `all-MiniLM-L6-v2` (198 jogos) | Unidade 4 — Multilíngue (198 jogos) | Unidade 4 — Multilíngue (**1.000 jogos**) |
| :---: | :--- | :--- | :--- | :--- |
| **1º** | Mario Kart Wii (0,257; Racing) | Mario Kart DS (0,403; Racing) | Fall Guys (0,411; **Racing**) | Crash Team Racing (0,576; **Racing**) |
| **2º** | Mario Kart DS (0,208; Racing) | Mario Kart Wii (0,345; Racing) | Mario Kart DS (0,389; **Racing**) | Need for Speed: Heat (0,551; **Racing**) |
| **3º** | Fortnite (0,170; Shooter) | Rocket League (0,325; Racing) | Mario Kart 8 Deluxe (0,349; **Racing**) | Need for Speed: Most Wanted 2012 (0,511; **Racing**) |
| **4º** | GTA V (0,143; Adventure) | Fall Guys (0,279; Racing) | Mario Kart Wii (0,335; **Racing**) | Need for Speed: Underground 2 (0,497; **Racing**) |
| **5º** | Rocket League (0,139; Racing) | GTA V (0,276; Adventure) | Battlefield 1 (0,332; Shooter) | Need for Speed: Most Wanted 2005 (0,497; **Racing**) |

Com a expansão da base para **1.000 jogos**, a consulta `racing` atingiu **5/5 jogos puros de corrida (100% de precisão no Top-5)**, eliminando o falso positivo lexical *Fortnite* (Unidade 3) e os ruídos de cauda *GTA V* e *Battlefield 1* (base de 198 jogos). Ao mesmo tempo, o Top-5 revelou uma nuance do Backloggd: **remakes e relançamentos** (como *Need for Speed: Most Wanted* de 2005 e 2012) constam como entradas distintas no catálogo e podem ocupar mais de uma posição no ranking.

---

## 4. Avaliação e Interpretação dos Resultados (Seção 3)

1. **Em que medida os objetivos inicialmente propostos foram alcançados?**  
   Os objetivos foram plenamente atingidos em nível de aplicação web funcional: a base do Backloggd foi ampliada de **198 para 1.000 jogos** e integrada a um recomendador com busca semântica bilíngue, filtros estruturados e explicações fundamentadas por RAG + LLM, superando o erro 401 da API Jev registrado na Unidade 3.
2. **Quais técnicas apresentaram resultados mais adequados ao problema investigado?**  
   A combinação de **embeddings densos multilíngues** (`paraphrase-multilingual-MiniLM-L12-v2`), **filtros estruturados** e **decomposição vetorial por campo/sentença** foi a mais adequada: resolve sinonímia e consultas PT→EN sem tradução manual, garante precisão determinística nos metadados e expõe com transparência a evidência textual de cada recomendação.
3. **As técnicas avançadas e os LLMs trouxeram melhorias ou novas possibilidades? Quais?**  
   Sim: permitiram consultas naturais em português sobre sinopses em inglês, justificativas analíticas (`reason`, `match_points` e `tradeoffs`), memória curta de conversação (3 turnos) e controle de alucinação via saída JSON com validação estrita de IDs.
4. **Quais são as principais limitações técnicas e metodológicas?**  
   Presença de múltiplas versões/remakes de um mesmo título no Backloggd (~30 títulos homônimos com anos distintos, como *Need for Speed: Most Wanted* 2005/2012); sensibilidade dos embeddings ao tamanho e detalhamento das sinopses; dependência de chave externa (`GOOGLE_API_KEY`) e limites de cota para o modo agente; e ausência de um benchmark anotado por humanos para métricas formais.
5. **Como a qualidade dos resultados foi verificada?**  
   Por comparação controlada em 3 estágios na consulta `"racing"` (Unidade 3 198 jogos → Unidade 4 198 jogos → Unidade 4 1.000 jogos), por bateria de consultas bilíngues analisando tags, decomposição vetorial e sentença-evidência, e por testes automatizados de validação JSON/anti-alucinação, fallback local e carregamento da interface via `streamlit.testing.v1.AppTest`.
6. **Quais aprimoramentos poderiam ser realizados futuramente?**  
   Agrupar/deduplicar remakes e relançamentos por obra; coletar resenhas de usuários (viabilizando análise de sentimento e recomendações por percepção da comunidade); adotar busca híbrida (BM25 + embeddings com *Reciprocal Rank Fusion*) e re-ranking com cross-encoder; e avaliar com `Precision@k` e `nDCG@k` em consultas rotuladas.

---

## 5. Como Executar Localmente

Requer **Python 3.11 ou 3.12**.

```bash
cd unidade4
python -m venv .venv
```

Ative o ambiente virtual, instale as dependências e inicie o Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Na primeira execução, o modelo multilíngue de embeddings será baixado do Hugging Face e os 1.000 vetores serão salvos em `.cache/`.

Para habilitar o agente Gemini por variável de ambiente (opcional — também é possível informar a chave diretamente pela barra lateral da interface):

- **PowerShell:**
  ```powershell
  $env:GOOGLE_API_KEY = "sua-chave"
  streamlit run app.py
  ```
- **Linux / macOS:**
  ```bash
  export GOOGLE_API_KEY="sua-chave"
  streamlit run app.py
  ```

---

## 6. Estrutura de Arquivos

- `app.py`: interface Streamlit (Modalidade B), filtros, exemplos clicáveis, campo opcional de chave API, abas de metodologia/técnicas e avaliação crítica.
- `rag_engine.py`: leitura do catálogo (`jogos_nlp_completo_1000.csv`), geração/cache de embeddings multilíngues, busca semântica com filtros e extração de evidências por campo/sentença.
- `recommendation_agent.py`: agente RAG opcional com Google Gemini (`gemini-3.1-flash-lite`), saída JSON estruturada, validação estrita de IDs e fallback local fundamentado.
- `jogos_nlp_completo_1000.csv`: catálogo principal expandido com 1.000 jogos coletados do Backloggd.
- `jogos_nlp_completo_200.csv`: recorte anterior (198 jogos) preservado para rastreabilidade e comparação com a Unidade 3.
- `miniatura_gamematch.png`: imagem miniatura (printscreen da aplicação em execução) para a Mostra Virtual de PLN.
- `requirements.txt`: dependências da aplicação.

---

## 7. Declaração de Uso Auxiliar de IA Generativa

Em conformidade com a Seção 5 das instruções da disciplina: ferramentas de IA generativa (**OpenAI Codex** e **Google Antigravity / Gemini**) foram utilizadas de forma auxiliar na programação da interface Streamlit, refatoração da validação de saídas JSON do agente e revisão/estruturação da documentação. Todas as buscas, métricas comparativas, verificações de funcionamento e análises críticas foram executadas e conferidas diretamente sobre o código e a base de dados do projeto.
