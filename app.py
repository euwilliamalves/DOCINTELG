import streamlit as st
import tempfile
import os
import hashlib
import uuid

from main import (
    leitura_documentos,
    banco_vetorial,
    resposta_chat,
    executar_chat
)


# =========================
# CONFIGURAÇÃO
# =========================

st.set_page_config(
    page_title="Assistente Inteligente de Documentos",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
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
""", unsafe_allow_html=True)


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
    type=["pdf", "docx", "txt", "csv"],
    accept_multiple_files=True
)


# =========================
# IDENTIFICAÇÃO DOS ARQUIVOS
# =========================

if documentos:

    hash_arquivos = hashlib.sha256()

    for documento in documentos:
        hash_arquivos.update(documento.name.encode("utf-8"))
        hash_arquivos.update(documento.getvalue())

    fingerprint = hash_arquivos.hexdigest()


    # =========================
    # PROCESSAMENTO DA BASE
    # =========================

    if fingerprint != st.session_state.fingerprint:

        arquivos_temp = []

        try:

            with st.spinner("📚 Processando documentos..."):

                # Criação dos arquivos temporários
                for documento in documentos:

                    extensao = os.path.splitext(
                        documento.name
                    )[1]

                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        delete=False,
                        suffix=extensao
                    ) as arquivo_temp:

                        arquivo_temp.write(documento.getvalue())

                        caminho_temp = arquivo_temp.name

                    # Agora armazenamos somente o caminho
                    arquivos_temp.append(caminho_temp)


                # =========================
                # CARREGAMENTO
                # =========================

                docs = leitura_documentos(arquivos_temp)


                # =========================
                # CRIAÇÃO DO BANCO VETORIAL
                # =========================

                banco = banco_vetorial(docs)


                # =========================
                # CONSTRUÇÃO DA CHAIN
                # =========================

                rag = resposta_chat(banco)


                # =========================
                # ARMAZENAMENTO NA SESSÃO
                # =========================

                st.session_state.banco = banco
                st.session_state.rag = rag

                st.session_state.fingerprint = fingerprint

                st.session_state.nomes_documentos = [
                    documento.name
                    for documento in documentos
                ]


                # Nova base = nova conversa
                st.session_state.messages = []

                st.session_state.session_id = uuid.uuid4().hex


            st.success("✅ Documentos processados com sucesso!")


        except Exception as erro:
        
            st.error("Falha ao processar os documentos.")
        
            st.exception(erro)

#            st.error(
#                "Não foi possível processar os documentos. "
#                "Verifique os arquivos enviados e tente novamente."
#           )

            # Detalhes técnicos disponíveis nos logs
#            print(f"Erro ao processar documentos: {erro}")


        finally:

            # =========================
            # EXCLUSÃO DOS TEMPORÁRIOS
            # =========================

            for caminho in arquivos_temp:

                if os.path.exists(caminho):
                    os.remove(caminho)


# =========================
# MOSTRAR DOCUMENTOS
# =========================

if st.session_state.nomes_documentos:

    st.sidebar.subheader("📚 Documentos")

    for nome in st.session_state.nomes_documentos:
        st.sidebar.write(f"📄 {nome}")


# =========================
# HISTÓRICO DO CHAT
# =========================

user_avatar = "👤"
system_avatar = "🧠"

for message in st.session_state.messages:

    if message["role"] == "user":

        with st.chat_message("user", avatar=user_avatar):
            st.markdown(message["content"])

    else:

        with st.chat_message("assistant", avatar=system_avatar):
            st.markdown(message["content"])


# =========================
# INPUT E PROCESSAMENTO
# =========================

prompt = st.chat_input("Digite sua mensagem...")


if prompt:

    # Mensagem do usuário
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user", avatar=user_avatar):
        st.markdown(prompt)


    # =========================
    # VERIFICAÇÃO DO BANCO
    # =========================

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
                    st.session_state.session_id
                )
            )


    # =========================
    # ARMAZENAMENTO DA RESPOSTA
    # =========================

    st.session_state.messages.append({
        "role": "assistant",
        "content": resposta
    })
