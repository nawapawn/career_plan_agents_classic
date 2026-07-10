import os

from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task

# ตั้งค่าโมเดลเริ่มต้นเป็น Gemini (สามารถเปลี่ยนเป็น gemini/gemini-1.5-pro ได้)
MODEL = os.getenv("MODEL", "gemini/gemini-1.5-flash")

def build_llm() -> LLM:
    return LLM(
        model=MODEL,
        temperature=0.3,
        # CrewAI จะดึงค่า GEMINI_API_KEY จาก Environment Variables อัตโนมัติ
        # แต่คุณสามารถระบุชัดเจนตรงนี้ได้เช่นกัน
        api_key=os.getenv("GEMINI_API_KEY"),
    )

llm = build_llm()

@CrewBase
class CareerPlanAgents:
    """Career Plan Agents crew."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def career_profile_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["career_profile_analyst"],
            llm=llm,
            verbose=True,
        )

    @agent
    def qualification_gap_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["qualification_gap_analyst"],
            llm=llm,
            verbose=True,
        )

    @agent
    def development_plan_designer(self) -> Agent:
        return Agent(
            config=self.agents_config["development_plan_designer"],
            llm=llm,
            verbose=True,
        )

    @agent
    def self_assessment_coach(self) -> Agent:
        return Agent(
            config=self.agents_config["self_assessment_coach"],
            llm=llm,
            verbose=True,
        )

    @task
    def analyze_profile_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_profile_task"],
        )

    @task
    def analyze_gap_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_gap_task"],
        )

    @task
    def create_development_plan_task(self) -> Task:
        return Task(
            config=self.tasks_config["create_development_plan_task"],
        )

    @task
    def write_final_report_task(self) -> Task:
        return Task(
            config=self.tasks_config["write_final_report_task"],
            output_file="output/career_plan_report.md",
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )