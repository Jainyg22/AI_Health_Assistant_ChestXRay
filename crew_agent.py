import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM

# Load environment configuration
load_dotenv()

def generate_ai_report(
    patient,
    diseases,
    confidence,
    risk,
    symptoms,
    severity,
):
    """Generate a structured medical summary using CrewAI and Gemini LLM."""
    model_name = os.getenv("MODEL", "gemini/gemini-1.5-flash")
    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        os.environ["GEMINI_API_KEY"] = api_key

    # Initialize LLM with Gemini model settings
    llm = LLM(
        model=model_name,
        api_key=api_key,
        temperature=0.3
    )

    # Configure report generation agent
    health_agent = Agent(
        role="Medical Report Generator",
        goal="Generate a professional health report from the provided medical findings.",
        backstory="""
        You are an AI medical assistant.
        Only summarize the supplied information.
        Do not invent diseases.
        Do not prescribe medicines.
        Provide only general recommendations.
        """,
        llm=llm,
        verbose=False,
    )

    # Define task specifications and prompt context
    task = Task(
        description=f"""
        Patient Information

        {patient}

        Detected Diseases

        {diseases}

        Disease Confidence

        {confidence}

        Risk Level

        {risk}

        Symptoms

        {symptoms}

        Severity

        {severity}

        Generate
        1. Patient Summary
        2. Findings
        3. Recommendations
        4. Follow-up Advice
        5. Disclaimer
        Use simple English.
        """,
        expected_output="Professional medical summary.",
        agent=health_agent,
    )

    # Execute crew task
    crew = Crew(
        agents=[health_agent],
        tasks=[task],
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)