
def generate_security_report(prediction, top_features):

    if prediction == 1:
        status = "MALICIOUS"
        explanation = (
            "The model detected suspicious network activity."
        )
        recommendation = (
            "Investigate the traffic source and destination. "
            "Review the connection logs."
        )

    else:
        status = "BENIGN"
        explanation = (
            "The model did not identify suspicious "
            "characteristics in this network record."
        )
        recommendation = (
            "Continue normal network monitoring."
        )

    report = f"""
    ===== NETWORK SECURITY REPORT =====

    Detection Status: {status}

    Explanation:
    {explanation}

    Important Contributing Features:
    """

    for feature, contribution in top_features:
        report += f"\n- {feature}: {contribution:.4f}"

    report += f"""

    Recommended Action:
    {recommendation}

    ===================================
    """

    return report


# Example test
if __name__ == "__main__":

    sample_features = [
        ("Flow Duration", 0.85),
        ("Packet Length Mean", 0.65),
        ("Flow Bytes/s", 0.42)
    ]

    result = generate_security_report(
        prediction=1,
        top_features=sample_features
    )

    print(result)
