from app import Faq, SessionLocal, encoder


EXAMPLES = [
    (
        "How do I reset my password?",
        "Use the 'Forgot Password' link on the login page and follow the email instructions.",
    ),
    (
        "What are your opening hours?",
        "Mon-Fri 9 AM-6 PM, Sat 10 AM-2 PM, Sun closed.",
    ),
    (
        "How can I contact support?",
        "Email support@example.com or call +1-555-123-4567.",
    ),
    (
        "How do I update my billing info?",
        "Go to Settings > Billing > Update Card/Address.",
    ),
    (
        "Where can I find the user manual?",
        "The user manual is available in the Help section of our website.",
        ),
]


def main() -> None:
    with SessionLocal() as db:
        existing_questions = {
            question for (question,) in db.query(Faq.question).filter(
                Faq.question.in_([question for question, _ in EXAMPLES])
            ).all()
        }
        new_examples = [
            (question, answer)
            for question, answer in EXAMPLES
            if question not in existing_questions
        ]

        for question, answer in new_examples:
            embedding = encoder.encode(question, convert_to_numpy=True).tolist()
            db.add(Faq(question=question, answer=answer, embedding=embedding))

        db.commit()
        print(f"Seeded {len(new_examples)} FAQs; {len(existing_questions)} already existed.")


if __name__ == "__main__":
    main()
