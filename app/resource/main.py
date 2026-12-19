import streamlit as st
from langchain_community.document_loaders import WebBaseLoader
import time

from chains import Chain
from portfolio import Portfolio
from utils import clean_text


def create_streamlit_app(llm, portfolio, clean_text):

    # Sidebar
    with st.sidebar:
        st.markdown("## 🛠️ Tech Stack")
        tech_stack = ["Python", "Streamlit", "LangChain", "Groq API", "GPT-OSS 120B", "ChromaDB", "BeautifulSoup"]
        for tech in tech_stack:
            st.markdown(f"✅ `{tech}`")
        st.markdown("---")
        st.markdown("### 📖 How to Use:")
        st.markdown("1. 🔗 Paste a job posting URL")
        st.markdown("2. ⚡ Click **Generate Email**")
        st.markdown("3. 📋 Copy the generated email")
        st.markdown("---")
        st.markdown("**Built by Aditya Gupta**")
        st.markdown("Powered by Groq + GPT-OSS 120B 🚀")

    # Title
    st.title("🚀 AI-Powered Cold Email Generator")
    st.markdown("Paste any company job URL and let AI extract job details and generate a personalized cold email in seconds.")
    st.markdown("---")

    # AI Pipeline - Vertical
    st.markdown("### ⚙️ AI Pipeline")
    pipeline_col, main_col = st.columns([1, 2])
    with pipeline_col:
        st.markdown("""
        <div style='background-color:#1e1e2e; padding:20px; border-radius:10px; text-align:center;'>
            <p>🔗 Job URL</p>
            <p>⬇️</p>
            <p>🌐 Web Scraping</p>
            <p>⬇️</p>
            <p>🧠 GPT-OSS 120B</p>
            <p>⬇️</p>
            <p>📄 Extract Skills & Role</p>
            <p>⬇️</p>
            <p>✉️ Personalized Cold Email</p>
        </div>
        """, unsafe_allow_html=True)

    with main_col:
        # URL Input
        url_input = st.text_input("🔗 Enter Job Posting URL:", placeholder="https://example.com")
        
        # Styled Generate Button
        st.markdown("""
        <style>
        div.stButton > button {
            background-color: #0066cc;
            color: white;
            font-size: 18px;
            padding: 10px;
            border-radius: 8px;
            border: none;
            width: 100%;
        }
        div.stButton > button:hover {
            background-color: #0052a3;
            color: white;
        }
        </style>
        """, unsafe_allow_html=True)
        
        submit_button = st.button("⚡ Generate Email")

        if submit_button:
            if not url_input:
                st.warning("⚠️ Please enter a URL first!")
            else:
                try:
                    # Progress messages
                    progress_placeholder = st.empty()

                    progress_placeholder.info("🔍 Reading job posting...")
                    loader = WebBaseLoader(
                        web_paths=[url_input],
                        header_template={
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                        }
                    )
                    docs = loader.load()
                    data = clean_text(docs[0].page_content) if docs else ""
                    time.sleep(0.5)

                    if len(data.strip()) < 100:
                        progress_placeholder.empty()
                        st.warning("⚠️ This website blocked automated scraping or returned an empty page. Try another job board URL (e.g., Greenhouse, Lever, or Workday).")
                        st.stop()

                    progress_placeholder.info("🧠 Extracting skills...")
                    portfolio.load_portfolio()
                    jobs = llm.extract_jobs(data)
                    time.sleep(0.5)

                    progress_placeholder.info("📄 Matching portfolio...")
                    time.sleep(0.5)

                    progress_placeholder.info("✉️ Generating personalized email...")
                    time.sleep(0.5)

                    progress_placeholder.empty()

                    if not jobs:
                        st.warning("⚠️ No job details could be extracted from this URL. The posting may be expired or dynamically loaded via JavaScript.")
                    else:
                        for job in jobs:
                            skills = job.get('skills', [])
                            if isinstance(skills, str):
                                skills = [skills]
                            links = portfolio.query_links(skills)
                            email = llm.write_mail(job, links)

                            # Success box
                            st.success("✅ Job Successfully Analyzed!")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.markdown("✔️ Role Found")
                            with col2:
                                st.markdown("✔️ Skills Extracted")
                            with col3:
                                st.markdown("✔️ Email Generated")

                            st.markdown("---")

                            # Job Details Card
                            st.markdown("### 🎯 Job Details")
                            st.markdown(f"💼 **Role:** {job.get('role', 'N/A')}")
                            st.markdown(f"🎯 **Experience:** {job.get('experience', 'N/A')}")
                            st.markdown(f"🛠️ **Skills:**")
                            for skill in skills:
                                st.markdown(f"• {skill}")

                            st.markdown("---")

                            # Email Preview
                            st.markdown("### 📧 Generated Cold Email")
                            st.code(email, language='markdown')
                            st.info("📋 Click the copy icon on the top right of the email box to copy!")

                except Exception as e:
                    st.error(f"❌ An Error Occurred: {e}")

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>Built by <b>Aditya Gupta</b> | Powered by Groq + GPT-OSS 120B 🚀</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    chain = Chain()
    portfolio = Portfolio()
    st.set_page_config(layout="wide", page_title="AI Cold Email Generator", page_icon="📧")
    create_streamlit_app(chain, portfolio, clean_text)
