import hashlib
import os
import tempfile
import uuid
import streamlit as st

from main import banco_vetorial, executar_chat, resposta_chat


# =========================
# CONFIGURAÇÃO
# =========================

st.set_page_config(
    page_title="Assistente Inteligente de Documentos",
    page_icon="🤖",
    layout="centered",
)

st.markdown(
    """
<style>
.block-container {
    max-width: 1000px;
    padding-top: 2rem;
}
[data-testid="stChatMessage"] {
    background-color: transparent !important;
}
[data-testid="stChatMessageContent"] {
    background-color: transparent !important;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("Geração Aumentada por Recuperação")
st.caption("Assistente Inteligente de Documentos")


# =========================
# INICIALIZAÇÃO DA SESSÃO
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

if "banco" not in st.session_state:
    st.session_state.banco = None

if "rag" not in st.session_state:
    st.session_state.rag = None

if "fingerprint" not in st.session_state:
    st.session_state.fingerprint = None

if "nomes_documentos" not in st.session_state:
    st.session_state.nomes_documentos = []


# =========================
# UPLOAD DOS DOCUMENTOS
# =========================

documentos = st.file_uploader(
    "📎 Envie seus documentos",
    type=["pdf", "docx", "pptx", "xlsx", "html", "md", "txt", "csv"],
    accept_multiple_files=True,
)


# =========================
# IDENTIFICAÇÃO E PROCESSAMENTO
# =========================

if documentos:
    hash_geral = hashlib.sha256()
    arquivos_info = []

    for documento in documentos:
        conteudo = documento.getvalue()
        hash_individual = hashlib.sha256(conteudo).hexdigest()

        hash_geral.update(documento.name.encode("utf-8"))
        hash_geral.update(conteudo)

        arquivos_info.append({
            "nome": documento.name,
            "conteudo": conteudo,
            "hash": hash_individual,
        })

    fingerprint = hash_geral.hexdigest()

    if fingerprint != st.session_state.fingerprint:
        arquivos_temp = []

        try:
            with st.spinner("📚 Processando e indexando documentos..."):
                for item in arquivos_info:
                    extensao = os.path.splitext(item["nome"])[1]

                    with tempfile.NamedTemporaryFile(
                        mode="wb", delete=False, suffix=extensao
                    ) as arquivo_temp:
                        arquivo_temp.write(item["conteudo"])
                        caminho_temp = arquivo_temp.name

                    item["caminho"] = caminho_temp
                    arquivos_temp.append(caminho_temp)

                # Indexação incremental usando o session_id atual
                banco = banco_vetorial(
                    arquivos_info, session_id=st.session_state.session_id
                )

                # Mantém a chain existente se já criada, ou inicializa uma nova
                if st.session_state.rag is None:
                    rag = resposta_chat(banco)
                else:
                    rag = resposta_chat(banco)

                st.session_state.banco = banco
                st.session_state.rag = rag
                st.session_state.fingerprint = fingerprint
                st.session_state.nomes_documentos = [
                    d.name for d in documentos
                ]
                st.session_state.messages = []

            st.success("✅ Documentos processados com sucesso!")

        except Exception as erro:
            st.error("Falha ao processar os documentos.")
            st.exception(erro)

        finally:
            for caminho in arquivos_temp:
                if os.path.exists(caminho):
                    os.remove(caminho)


# =========================
# SIDEBAR (DOCUMENTOS E CONTROLES)
# =========================

if st.session_state.nomes_documentos:
    st.sidebar.subheader("📚 Documentos Indexados")
    for nome in st.session_state.nomes_documentos:
        st.sidebar.write(f"📄 {nome}")

    if st.sidebar.button("🗑️ Limpar conversa"):
        st.session_state.messages = []
        st.session_state.session_id = uuid.uuid4().hex
        if st.session_state.banco:
            st.session_state.rag = resposta_chat(st.session_state.banco)
        st.rerun()


# =========================
# HISTÓRICO DO CHAT
# =========================

user_avatar = "👤"
system_avatar = "🧠"

for message in st.session_state.messages:
    avatar = user_avatar if message["role"] == "user" else system_avatar
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])


# =========================
# INPUT E PROCESSAMENTO
# =========================

prompt = st.chat_input("Digite sua mensagem...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar=user_avatar):
        st.markdown(prompt)

    if st.session_state.rag is None:
        resposta = "📎 Primeiro envie pelo menos um documento."
        with st.chat_message("assistant", avatar=system_avatar):
            st.markdown(resposta)
    else:
        with st.chat_message("assistant", avatar=system_avatar):
            resposta = st.write_stream(
                executar_chat(
                    prompt,
                    st.session_state.rag,
                    st.session_state.session_id,
                )
            )

    st.session_state.messages.append(
        {"role": "assistant", "content": resposta}
    )
