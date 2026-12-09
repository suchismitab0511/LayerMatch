import json
import csv
import io
import os
from datetime import datetime

CSV_HEADER = [
    "Rank", "Name", "File", "Final Score",
    "Semantic", "Skills", "Experience", "Education", "Explanation"
]


def build_output(ranked_candidates, jd_data, retrieval_info=None, timestamp=None):
    """Serializable results dict shared by file export and UI downloads."""
    output = {
        "job_title": jd_data.get("job_title", "Unknown"),
        "generated_at": timestamp or datetime.now().strftime("%Y%m%d_%H%M%S"),
        "total_candidates": len(ranked_candidates),
        "retrieval": retrieval_info or {},
        "ranked_candidates": []
    }

    for candidate in ranked_candidates:
        output["ranked_candidates"].append({
            "rank": candidate["rank"],
            "name": candidate["name"],
            "filename": candidate["filename"],
            "final_score": candidate["scores"]["final_score"],
            "retrieval_score": candidate.get("retrieval_score"),
            "score_breakdown": {
                "semantic": candidate["scores"]["semantic_score"],
                "skills": candidate["scores"]["skill_score"],
                "experience": candidate["scores"]["experience_score"],
                "education": candidate["scores"]["education_score"],
            },
            "matched_skills": candidate["scores"]["matched_skills"],
            "explanation": candidate.get("explanation", ""),
            "evidence": [
                {
                    "requirement": r["requirement"],
                    "type": r["type"],
                    "best_similarity": r["best_similarity"],
                    "top_passage": r["passages"][0] if r["passages"] else None,
                }
                for r in (candidate.get("evidence") or {}).get("requirements", [])
            ],
        })
    return output


def _write_csv(output, f):
    writer = csv.writer(f)
    writer.writerow(CSV_HEADER)
    for candidate in output["ranked_candidates"]:
        writer.writerow([
            candidate["rank"],
            candidate["name"],
            candidate["filename"],
            candidate["final_score"],
            candidate["score_breakdown"]["semantic"],
            candidate["score_breakdown"]["skills"],
            candidate["score_breakdown"]["experience"],
            candidate["score_breakdown"]["education"],
            candidate["explanation"]
        ])


def to_json_string(output):
    return json.dumps(output, indent=2)


def to_csv_string(output):
    buf = io.StringIO()
    _write_csv(output, buf)
    return buf.getvalue()


def save_results(ranked_candidates, jd_data, output_dir="output", retrieval_info=None):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = build_output(ranked_candidates, jd_data, retrieval_info, timestamp)

    json_path = os.path.join(output_dir, f"ranked_candidates_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(to_json_string(output))
    print(f"  JSON saved: {json_path}")

    csv_path = os.path.join(output_dir, f"ranked_candidates_{timestamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        _write_csv(output, f)
    print(f"  CSV saved: {csv_path}")

    return json_path, csv_path
