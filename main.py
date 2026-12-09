import os
from parser.resume_parser import parse_all_resumes
from output_writer.writer import save_results
from pipeline import run_pipeline, PipelineError, TOTAL_STEPS
from config import RESUME_DIR, JD_FILE, RAG_TOP_K

def validate_inputs():
    errors = []

    with open(JD_FILE, "r", encoding="utf-8") as f:
        jd_content = f.read().strip()
    if not jd_content:
        errors.append("job_description.txt is empty")

    resume_files = [
        f for f in os.listdir(RESUME_DIR)
        if f.endswith((".pdf", ".docx"))
    ]
    if not resume_files:
        errors.append("No PDF or DOCX files found in data/resumes/")

    if errors:
        print("\nERROR — Cannot proceed:")
        for e in errors:
            print(f"  - {e}")
        exit(1)

    print(f"  Found JD: {len(jd_content)} characters")
    print(f"  Found {len(resume_files)} resume(s)\n")


def cli_progress(step, message, fraction=None):
    print(f"[{step}/{TOTAL_STEPS}] {message}")


def main():
    print("\n" + "="*60)
    print("   LAYERMATCH — AI Candidate Ranking Engine (RAG)")
    print("="*60 + "\n")

    print("Validating inputs...")
    validate_inputs()

    with open(JD_FILE, "r", encoding="utf-8") as f:
        jd_text = f.read()

    print("Parsing resumes...")
    resumes = parse_all_resumes(RESUME_DIR)
    print()

    try:
        ranked, jd_data, retrieval_info = run_pipeline(
            jd_text, resumes, top_k=RAG_TOP_K, progress=cli_progress
        )
    except PipelineError as e:
        print(f"\nERROR — {e}")
        exit(1)

    print(f"\n  Job Title: {jd_data.get('job_title', 'Unknown')}")
    print(f"  Shortlisted {retrieval_info['shortlisted']} of {retrieval_info['pool_size']} candidates")
    if retrieval_info["extraction_failed"]:
        print(f"  Skipped (extraction failed): {', '.join(retrieval_info['extraction_failed'])}")

    print("\nSaving results...")
    save_results(ranked, jd_data, retrieval_info=retrieval_info)

    print("\n" + "="*60)
    print("   RANKING COMPLETE")
    print("="*60)
    for candidate in ranked:
        print(f"\n  #{candidate['rank']} {candidate['name']} "
              f"— Score: {candidate['scores']['final_score']}")
        print(f"     {candidate['explanation'][:120]}...")
    print()


if __name__ == "__main__":
    main()
