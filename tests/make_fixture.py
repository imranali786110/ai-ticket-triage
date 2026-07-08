"""
make_fixture.py

Generates a small SYNTHETIC ticket dataset for offline pipeline
testing. NOT the real dataset — templates + randomised details, used
only to prove the code runs end-to-end without a Kaggle download.
Always train on the real dataset (via data_loader.download_dataset)
for actual results.
"""

import random

import pandas as pd

random.seed(42)

TEMPLATES = {
    "Hardware": [
        "my laptop screen is flickering and sometimes goes black for a few seconds",
        "the office printer on floor {n} is jammed again and wont clear the paper",
        "keyboard keys are sticking on my workstation, several keys dont register",
        "monitor wont turn on even though the power cable is connected properly",
        "laptop battery drains fully within one hour even when almost new",
    ],
    "Access": [
        "i cannot log into the vpn from home, it says credentials invalid",
        "my account got locked out after failed login attempts please reset",
        "requesting access to the shared drive for the finance team",
        "two factor authentication code never arrives on my phone",
        "i was removed from a distribution group i still need access to",
    ],
    "Storage": [
        "my mailbox is full and i cannot send or receive new emails",
        "shared drive shows storage almost full, need more space allocated",
        "cannot upload files larger than 20mb to the team folder",
        "old backups are taking up all available space on the server",
        "file sync keeps failing due to insufficient cloud storage quota",
    ],
    "HR Support": [
        "how do i update my bank details for payroll in the hr system",
        "need help submitting my leave application, the form keeps erroring",
        "payslip for last month is missing from the employee portal",
        "requesting information about the annual performance review cycle",
        "cannot see my updated job title reflected in the hr directory",
    ],
    "Internal Project": [
        "requesting a new project workspace to be set up for the q3 initiative",
        "need the reporting dashboard updated with the new kpi definitions",
        "project timeline in the tracker doesnt match the latest plan",
        "asking for additional licenses for the new automation project team",
        "internal tool is missing the export feature needed for the audit",
    ],
    "Administrative rights": [
        "requesting admin rights on my machine to install approved software",
        "need elevated permissions to configure the new reporting server",
        "software installation is blocked, i need local admin temporarily",
        "requesting sudo access on the linux build server for deployment",
        "admin console access needed to manage the department mailboxes",
        "requesting access permissions to be elevated for the new system",
    ],
    "Purchase": [
        "requesting approval to purchase a second monitor for my desk",
        "need a quote for 10 new laptops for the incoming graduate cohort",
        "software license renewal is due next month, please process purchase",
        "requesting budget approval for a new ergonomic chair",
        "need to order replacement charging cables for the team",
    ],
    "Miscellaneous": [
        "the meeting room booking system is showing the wrong timezone",
        "office wifi keeps disconnecting every few minutes on the 3rd floor",
        "requesting the office directory be updated with new starters",
        "general question about the new building access policy",
        "the intranet homepage links are pointing to outdated pages",
    ],
}


def make_synthetic_tickets(n_per_category=120, seed=42, noise_rate=0.08) -> pd.DataFrame:
    """
    noise_rate: fraction of tickets given a randomly wrong label, to
    simulate the real-world messiness of human-tagged ticket data
    (mis-routed tickets, ambiguous wording) rather than an artificially
    perfect synthetic set. Real ticket datasets are never 100%
    separable — a demo that shows 100% accuracy is a sign the test
    data is too easy, not that the model is unusually good.
    """
    rng = random.Random(seed)
    categories = list(TEMPLATES.keys())
    rows = []
    for category, templates in TEMPLATES.items():
        for _ in range(n_per_category):
            template = rng.choice(templates)
            text = template.format(n=rng.randint(1, 9))
            if rng.random() < 0.3:
                text = "hi team, " + text
            if rng.random() < 0.3:
                text = text + " please advise asap"

            # inject label noise to simulate real-world ambiguity
            label = category
            if rng.random() < noise_rate:
                label = rng.choice([c for c in categories if c != category])

            rows.append({"text": text, "category": label})
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    df = make_synthetic_tickets()
    df.to_csv("data/tickets_SAMPLE.csv", index=False)
    print(f"Wrote {len(df)} synthetic tickets to data/tickets_SAMPLE.csv")
    print(df["category"].value_counts())
