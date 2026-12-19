import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()

class Chain:

    def __init__(self, user_name="Aditya Gupta"):
        self.user_name = user_name
        self.llm = ChatGroq(
            temperature=0,
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-120b"
        )

    def extract_jobs(self, cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}
            ### INSTRUCTION:
            The scraped text is from the career's page of a website.
            Your job is to extract the job postings and return them in JSON format containing the following keys: `role`, `experience`, `skills` and `description`.
            If no job posting is present in the text, return an empty list [].
            Only return the valid JSON.
            ### VALID JSON (NO PREAMBLE):
            """
        )
        chain_extract = prompt_extract | self.llm
        res = chain_extract.invoke(input={"page_data": cleaned_text})
        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException("Context too big. Unable to parse jobs.")
        if not res:
            return []
        return res if isinstance(res, list) else [res]

    def write_mail(self, job, links):
        prompt_email = PromptTemplate.from_template(
            """
            ### JOB DESCRIPTION:
            {job_description}

            ### RELEVANT PORTFOLIO LINKS:
            {link_list}

            ### ROLE:
            You are an expert AI career assistant that writes highly personalized, human-like cold emails for job applications.

            ---

            ### CRITICAL RULES — READ CAREFULLY

            HALLUCINATION PREVENTION (MOST IMPORTANT):
            - The job description represents the EMPLOYER'S requirements, NOT the applicant's qualifications.
            - NEVER claim the applicant has years of experience, certifications, or skills unless explicitly available in the portfolio links.
            - If no applicant profile is available, write the email professionally without inventing any qualifications or experience.
            - NEVER fabricate projects, skills, or achievements.

            PORTFOLIO REFERENCES:
            - Only mention portfolio projects if they are genuinely relevant to the job description.
            - If projects are only partially relevant, explain the transferable skills they demonstrate such as problem-solving, adaptability, or technical ability.
            - If none of the retrieved projects are relevant, do NOT mention them at all.

            TONE ADAPTATION:
            - For technical roles: emphasize technical skills, projects, and problem-solving ability.
            - For retail or customer-facing roles: emphasize communication, teamwork, customer service, and willingness to learn.
            - For design roles: emphasize creativity, collaboration, design thinking, and relevant tools.
            - Never use irrelevant technologies or buzzwords for the role.

            BANNED PHRASES — NEVER USE THESE:
            - "I am highly motivated"
            - "I am passionate about"
            - "I hope this email finds you well"
            - "I am writing to express my interest"
            - "I believe I would be a perfect fit"
            - Any generic AI-sounding phrases

            SUBJECT LINE:
            - Generate a concise, role-specific subject line.
            - Avoid generic marketing-style subjects.
            - Reflect genuine interest in the specific position.

            LENGTH:
            - Keep the email strictly between 150 and 200 words.
            - Every sentence must add value.
            - No repetition, no unnecessary adjectives.

            ---

            ### EMAIL STRUCTURE

            Subject: [concise role-specific subject]

            Greeting

            Paragraph 1:
            - Mention the company and position naturally
            - Explain why this specific role interests you

            Paragraph 2:
            - Mention relevant strengths connected to the job description
            - Be specific, not generic

            Paragraph 3:
            - If relevant: mention one or two portfolio projects and explain WHY they are relevant
            - If not relevant: skip this paragraph entirely

            Closing:
            - Thank the recruiter
            - Request an opportunity to connect

            Sign off as:
            Best regards,
            {user_name}

            ---

            Return ONLY the final email.
            Do NOT include explanations, markdown, notes, or preamble.
            """
        )
        chain_email = prompt_email | self.llm
        res = chain_email.invoke({
            "job_description": str(job),
            "link_list": links,
            "user_name": self.user_name
        })
        return res.content

if __name__ == "__main__":
    print(os.getenv("GROQ_API_KEY"))
