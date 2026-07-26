"""
Test script for calling the FastAPI backend end-to-end.
Avoids the manual-JSON-escaping headache of pasting multi-line text into
Swagger UI -- the `requests` library handles JSON encoding (including
escaping newlines) automatically.

Make sure the API server is running first:
    uvicorn api:app --reload
"""

import requests

BASE_URL = "http://127.0.0.1:8000"

# --- Step 1: Upload the resume PDF ---
with open("sample_resume.pdf", "rb") as f:
    upload_response = requests.post(f"{BASE_URL}/upload", files={"file": f})

upload_response.raise_for_status()
upload_data = upload_response.json()

print("--- Upload response ---")
print(f"Extraction method: {upload_data['extraction_method']}")
print(f"Warning: {upload_data['warning']}")
print(f"Bullets found ({len(upload_data['bullets'])}):")
for b in upload_data["bullets"]:
    print(f"  - {b}")

input("\nReview the bullets above. Press Enter to continue to /analyze (this will take a while), or Ctrl+C to stop here...")

print("\nSending request to /analyze -- this can take several minutes with no output, please be patient...")



# --- Step 2: Paste your job description here (plain multi-line text is fine) ---
job_description = """
Full job description
Overview

We are seeking a dynamic and highly organized Leasing Manager to lead our property leasing operations with enthusiasm and professionalism. In this pivotal role, you will oversee the leasing process from initial inquiry to lease signing, ensuring a seamless experience for prospective tenants while maximizing occupancy rates.

Responsibilities

Manage the entire leasing cycle, including marketing available units, conducting property tours, and negotiating lease terms to secure qualified tenants.
Utilize property management software such as Yardi and OneSite to maintain accurate records of leasing activities, tenant information, and vacancy status.
Ensure all lease or rental agreements comply with Fair Housing regulations, landlord-tenant law, LIHTC requirements, and Section 8 guidelines.
Coordinate with legal administrative teams to prepare, review, and execute lease contracts while maintaining meticulous filing and data entry records.
Handle tenant inquiries via phone or in person with professional phone etiquette and excellent customer service skills.
Oversee property maintenance coordination to ensure units are move-in ready and meet quality standards.
Resolve conflicts effectively through conflict management techniques.

Qualifications

Proven experience in property management or leasing within a property management company environment.
Strong knowledge of landlord-tenant law, Fair Housing regulations, LIHTC compliance, and Section 8 procedures.
Proficiency in property management software such as Yardi, OneSite, and CMMS.
Demonstrated ability in sales, negotiation, and contract management with excellent conflict resolution skills.
Administrative experience including data entry, filing, and handling legal documents related to leases.
NJ Real Estate license is a must
"""

# --- Step 3: Call /analyze with the bullets from upload + the job description ---
analyze_response = requests.post(
    f"{BASE_URL}/analyze",
    json={
        "resume_bullets": upload_data["bullets"][:1],
        "job_description": job_description,
    },
)

analyze_response.raise_for_status()
analyze_data = analyze_response.json()

print("\n\n--- Analyze response ---")
print(f"Summary: {analyze_data['summary']}")

if analyze_data["requirement_judgments"]:
    print("\nRequirement judgments:")
    for j in analyze_data["requirement_judgments"]:
        print(f"  [{j['match'].upper()}] {j['requirement']}")
        print(f"      reasoning: {j['reasoning']}")

print("\nBullet rewrites:")
for r in analyze_data["bullet_rewrites"]:
    print(f"\n  Original: {r['original']}")
    print(f"  Improved: {r['improved']}")
    print(f"  Applied advice: {r['applied_advice']}")
