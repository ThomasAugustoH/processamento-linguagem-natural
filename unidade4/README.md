# GameMatch — Recomendador Semântico de Jogos (Unidade 4)

**Mostra Virtual de PLN — Processamento de Linguagem Natural (FURB, 2026/2)**  
**Modalidade escolhida:** Modalidade B — Aplicação web funcional  
**Autores:** Gabriel Ribas Cestari e Thomas Augusto Haskel  
**Repositório:** https://github.com/ThomasAugustoH/processamento-linguagem-natural  
**Link público da aplicação:** _[Inserir URL após publicação no Streamlit Community Cloud / Hugging Face Spaces]_

**Palavras-chave:** Recomendação de Jogos · RAG · Busca Semântica

---

## Resumo

O **GameMatch** é uma aplicação web interativa de recomendação de jogos eletrônicos construída sobre uma base de **198 jogos** coletados da plataforma **Backloggd** (`jogos_nlp_completo.csv`, cobrindo lançamentos de 1985 a 2026, 20 tags/gêneros, 42 plataformas e nota média de 3,91/5). Os textos originais em inglês e metadados do catálogo são preservados sem tradução manual e indexados localmente com embeddings densos multilíngues (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensões), permitindo consultas em português ou inglês combinadas a filtros estruturados (plataforma, tag/gênero, nota média mínima e faixa de anos). Sobre os títulos recuperados pelo RAG, um agente opcional baseado no modelo **Google Gemini (`gemini-3.1-flash-lite`)** gera justificativas em JSON estruturado com validação estrita de IDs contra o catálogo (prevenindo alucinações) e fallback automático para o modo local quando nenhuma chave de API é informada. Em comparação à Unidade 3, o pipeline bilíngue com metadados eliminou falsos positivos lexicais clássicos (como *Fortnite* na busca por `racing`), colocou 4 títulos de corrida nas 4 primeiras posições e viabilizou buscas naturais em português, embora ainda apresente ruído na cauda devido ao tamanho reduzido do catálogo.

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

- **É necessário informar chave de API?** **Não (opcional).** Sem chave de API, a aplicação funciona integralmente no modo **Busca Semântica Local** (embeddings multilíngues + filtros estruturados).
- **Fornecedor do LLM opcional:** **Google (Google Gemini API)** — chave `GOOGLE_API_KEY`.
- **Modelo e parâmetros:** `gemini-3.1-flash-lite`, acesso via **API** (`google-genai`), `temperature=0.2`, `max_output_tokens=2000`, `response_mime_type="application/json"`.
- **Formas de configurar a chave (nunca no código-fonte):**
  1. Diretamente na **barra lateral da interface web** (mantida apenas na memória da sessão atual);
  2. Via variável de ambiente `GOOGLE_API_KEY` antes de iniciar o Streamlit;
  3. Via `st.secrets["GOOGLE_API_KEY"]` em ambientes de deploy como o Streamlit Community Cloud.

---

## 3. Resultados, Exemplos e Comparação com a Unidade 3

### Exemplos verificados de entradas e saídas (198 jogos, sem filtros)

| Consulta | Top-3 recuperado (similaridade de cosseno) | Observação |
| :--- | :--- | :--- |
| `Combate medieval difícil estilo souls` | 1. **Dark Souls** (0,399) · 2. **The Elder Scrolls V: Skyrim** (0,386) · 3. **Red Dead Redemption** (0,380) | Consulta em português recuperou *Dark Souls* em 1º e *Skyrim* em 2º mesmo com sinopses em inglês; o 3º item mostra perda de especificidade na cauda. |
| `Plataforma 2D desafiador indie` | 1. **Journey** (0,458) · 2. **Hollow Knight** (0,453) · 3. **Inside** (0,451) | Todos têm tags `Indie` e `Platform`; *Hollow Knight* e *Inside* são 2D, enquanto *Journey* é 3D. |
| `jogo de corrida divertido com amigos` | 1. **Fall Guys** (0,447) · 2. **Mario Kart 8 Deluxe** (0,430) · 3. **Among Us** (0,383) | Combina jogos de corrida multiplayer e party game social sem exigir a palavra "racing". |
| `Jogo de terror psicológico com atmosfera sombria` | 1. **Dead by Daylight** (0,553) · 2. **Outlast** (0,518) · 3. **Half-Life 2** (0,500) | Dois jogos de terror no Top-2; *Half-Life 2* aparece em 3º pelo tom sombrio e baixa oferta de horror puro na base. |
| `A story-rich open-world RPG with exploration` | 1. **Bloodborne** (0,627) · 2. **Borderlands 2** (0,616) · 3. **Inside** (0,608) | Recupera RPGs no Top-2, mas *Inside* (3º) não é RPG de mundo aberto — exemplo de limitação com sinopses curtas. |

### Comparação Unidade 3 vs. Unidade 4 — Consulta `racing` (Top-5)

| Posição | Unidade 3 — TF-IDF (descrição) | Unidade 3 — `all-MiniLM-L6-v2` (descrição) | Unidade 4 — `paraphrase-multilingual-MiniLM-L12-v2` (texto + metadados) |
| :---: | :--- | :--- | :--- |
| **1º** | Mario Kart Wii (0,257; Racing) | Mario Kart DS (0,403; Racing) | Fall Guys (0,411; Indie, Platform, **Racing**) |
| **2º** | Mario Kart DS (0,208; Racing) | Mario Kart Wii (0,345; Racing) | Mario Kart DS (0,389; Arcade, **Racing**) |
| **3º** | Fortnite (0,170; Shooter) | Rocket League (0,325; Racing) | Mario Kart 8 Deluxe (0,349; Arcade, **Racing**) |
| **4º** | GTA V (0,143; Adventure) | Fall Guys (0,279; Racing) | Mario Kart Wii (0,335; **Racing**) |
| **5º** | Rocket League (0,139; Racing) | GTA V (0,276; Adventure) | Battlefield 1 (0,332; Shooter) |

Na Unidade 4, o modelo multilíngue com metadados eliminou o falso positivo lexical *Fortnite* (presente em BoW, TF-IDF e Word2Vec na Unidade 3) e concentrou **4 jogos com a tag `Racing` nas 4 primeiras posições**, trazendo *Mario Kart 8 Deluxe* para o Top-3. Em contrapartida, *Rocket League* deixou o Top-5 e *Battlefield 1* apareceu em 5º lugar, evidenciando que a concatenação de múltiplos campos no embedding pode diluir o peso de termos específicos quando a categoria tem poucos representantes na base.

---

## 4. Avaliação e Interpretação dos Resultados (Seção 3)

1. **Em que medida os objetivos inicialmente propostos foram alcançados?**  
   Os objetivos foram atingidos em nível de protótipo funcional completo: a base do Backloggd coletada na Unidade 1 evoluiu de experimentos isolados em notebooks para uma aplicação web interativa com busca semântica bilíngue, filtros estruturados e recomendações explicáveis via RAG + LLM, superando a falha de API (erro 401 no Jev) registrada na Unidade 3.
2. **Quais técnicas apresentaram resultados mais adequados ao problema investigado?**  
   A combinação de **embeddings densos multilíngues** (`paraphrase-multilingual-MiniLM-L12-v2`) com **filtros estruturados** foi a abordagem mais adequada: os embeddings resolvem sinonímia e consultas cross-língua (PT→EN), enquanto os filtros garantem precisão determinística em plataforma, gênero, nota e ano.
3. **As técnicas avançadas e os LLMs trouxeram melhorias ou novas possibilidades? Quais?**  
   Sim: permitiram consultas naturais em português sobre sinopses em inglês, justificativas contextualizadas que relacionam a intenção do usuário aos atributos de cada jogo, memória curta de conversação (3 turnos) e controle de alucinação por meio de saída JSON com validação estrita de IDs.
4. **Quais são as principais limitações técnicas e metodológicas?**  
   Catálogo pequeno (198 títulos, gerando ruído na cauda em nichos pouco representados); sinopses promocionais curtas que nem sempre descrevem mecânicas específicas; dependência de chave externa (`GOOGLE_API_KEY`) e limites de cota para o modo agente; e ausência de um conjunto anotado com julgamentos humanos de relevância para métricas padronizadas.
5. **Como a qualidade dos resultados foi verificada?**  
   Por comparação direta com o benchmark `"racing"` da Unidade 3, por testes qualitativos com consultas em português e inglês inspecionando aderência de tags e sinopses (tabela da Seção 3), e por testes da validação de schema/IDs e do fallback determinístico do agente.
6. **Quais aprimoramentos poderiam ser realizados futuramente?**  
   Expandir a base para milhares de títulos do Backloggd; coletar resenhas de usuários (habilitando análise de sentimento e recomendações por percepção da comunidade); adotar busca híbrida (BM25 + embeddings com *Reciprocal Rank Fusion*) e re-ranking com cross-encoder; e avaliar com `Precision@k` e `nDCG@k` em consultas rotuladas.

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

Na primeira execução, o modelo multilíngue de embeddings será baixado do Hugging Face e os vetores serão salvos em `.cache/`.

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
- `rag_engine.py`: leitura do catálogo (`jogos_nlp_completo.csv`), geração/cache de embeddings multilíngues e busca semântica com filtros.
- `recommendation_agent.py`: agente RAG opcional com Google Gemini (`gemini-3.1-flash-lite`), saída JSON estruturada, validação estrita de IDs e fallback local.
- `jogos_nlp_completo.csv`: catálogo de 198 jogos coletados do Backloggd.
- `requirements.txt`: dependências da aplicação.

---

## 7. Declaração de Uso Auxiliar de IA Generativa

Em conformidade com a Seção 5 das instruções da disciplina: ferramentas de IA generativa (**OpenAI Codex** e **Google Antigravity / Gemini**) foram utilizadas de forma auxiliar na programação da interface Streamlit, refatoração da validação de saídas JSON do agente e revisão/estruturação da documentação. Todas as buscas, métricas comparativas, verificações de funcionamento e análises críticas foram executadas e conferidas diretamente sobre o código e a base de dados do projeto.
