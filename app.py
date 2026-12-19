import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ================= CONFIGURATION =================

st.set_page_config(
    page_title="Customer Voice AI",
    page_icon="🤖",
    layout="wide"
)


# ================= CUSTOM CSS =================

st.markdown("""
<style>

.stApp {
    background-color: #f0f5ff;
    color: #172b4d;
}

header {
    background-color: transparent;
}

h1 {
    color: #123c69 !important;
    font-size: 36px !important;
    font-weight: 700 !important;
}

h2 {
    color: #1d4e89 !important;
}

h3 {
    color: #234e70 !important;
}

p, label, span {
    color: #172b4d;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #d6e4ff;
    box-shadow: 0px 4px 12px rgba(20,60,120,0.08);
}

[data-testid="stMetricLabel"] {
    color: #456b91 !important;
    font-size: 16px !important;
}

[data-testid="stMetricValue"] {
    color: #123c69 !important;
    font-size: 30px !important;
    font-weight: bold !important;
}

.stButton > button {
    background-color: #1d4e89;
    color: white !important;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #123c69;
    color: white !important;
}

[data-testid="stSidebar"] {
    background-color: #dce9ff;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ================= LOAD DATA =================

project_folder = Path(__file__).resolve().parent

data_file = project_folder / "data" / "complaints.csv"

data = pd.read_csv(data_file)

data.columns = data.columns.str.strip()

data["sentiment"] = (
    data["sentiment"].astype(str).str.strip().str.title()
)

data["customer_feedback"] = (
    data["customer_feedback"].astype(str)
)

sentiments = data["sentiment"]

total_feedback = len(data)

positive_count = (sentiments == "Positive").sum()

negative_count = (sentiments == "Negative").sum()

valid_count = positive_count + negative_count

satisfaction = (
    positive_count / valid_count * 100
    if valid_count > 0 else 0
)


# ================= SIDEBAR =================

st.sidebar.title("🤖 Customer Voice AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Customer Feedback",
        "Sentiment Prediction",
        "Add Feedback",
        "Reports"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-Powered Customer Feedback Analytics"
)


# ================= HEADER =================

st.title("🤖 Customer Voice AI")

st.subheader("AI-Powered Customer Feedback Analytics")

st.markdown(
    "Understand customer satisfaction, analyze complaints, "
    "and discover insights using Machine Learning."
)

st.markdown("---")


# ================= DASHBOARD =================

if page == "Dashboard":

    st.header("📊 Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Feedback",
        total_feedback
    )

    col2.metric(
        "Positive Feedback",
        positive_count
    )

    col3.metric(
        "Negative Feedback",
        negative_count
    )

    col4.metric(
        "Satisfaction Rate",
        f"{satisfaction:.1f}%"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📈 Sentiment Distribution")

        sentiment_counts = sentiments[
            sentiments.isin(["Positive", "Negative"])
        ].value_counts()

        if not sentiment_counts.empty:

            fig, ax = plt.subplots(figsize=(5, 4))

            ax.pie(
                sentiment_counts,
                labels=sentiment_counts.index,
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title("Customer Sentiment")

            st.pyplot(fig)

    with col2:

        st.subheader("📊 Complaints by Category")

        category_counts = data["category"].value_counts()

        fig2, ax2 = plt.subplots(figsize=(5, 4))

        category_counts.plot(
            kind="bar",
            ax=ax2
        )

        ax2.set_xlabel("Category")

        ax2.set_ylabel("Complaints")

        ax2.set_title("Complaint Categories")

        plt.xticks(rotation=35)

        plt.tight_layout()

        st.pyplot(fig2)

    st.markdown("---")

    st.subheader("📈 Sentiment by Category")

    sentiment_category = pd.crosstab(
        data["category"],
        data["sentiment"]
    )

    st.bar_chart(sentiment_category)

    st.subheader("🏆 Most Common Complaint")

    if not category_counts.empty:

        most_common = category_counts.idxmax()

        st.success(
            f"Most common complaint category: {most_common}"
        )


# ================= CUSTOMER FEEDBACK =================

elif page == "Customer Feedback":

    st.header("📋 Customer Feedback Records")

    st.dataframe(
        data[
            [
                "complaint_id",
                "customer_feedback",
                "category",
                "sentiment"
            ]
        ],
        use_container_width=True,
        height=450
    )


# ================= MACHINE LEARNING =================

elif page == "Sentiment Prediction":

    st.header("🤖 AI Sentiment Prediction")

    st.write(
        "Enter customer feedback to predict whether "
        "the sentiment is Positive or Negative."
    )

    user_feedback = st.text_area(
        "Enter customer feedback:",
        key="prediction_input"
    )

    if st.button(
        "Analyze Sentiment",
        key="analyze_btn"
    ):

        if user_feedback.strip():

            X = data["customer_feedback"]

            y = data["sentiment"]

            valid = y.isin(["Positive", "Negative"])

            X = X[valid]

            y = y[valid]

            if len(X) >= 2 and y.nunique() >= 2:

                model = Pipeline([
                    (
                        "tfidf",
                        TfidfVectorizer()
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced"
                        )
                    )
                ])

                model.fit(X, y)

                prediction = model.predict(
                    [user_feedback]
                )[0]

                if prediction == "Positive":

                    st.success(
                        f"😊 Predicted Sentiment: {prediction}"
                    )

                else:

                    st.error(
                        f"😟 Predicted Sentiment: {prediction}"
                    )

            else:

                st.warning(
                    "Training data needs Positive and Negative examples."
                )

        else:

            st.warning(
                "Please enter customer feedback."
            )


# ================= ADD FEEDBACK =================

elif page == "Add Feedback":

    st.header("📝 Add New Customer Feedback")

    new_feedback = st.text_area(
        "Enter customer feedback:",
        key="new_feedback_input"
    )

    if st.button(
        "Submit Feedback",
        key="submit_btn"
    ):

        if new_feedback.strip():

            existing = (
                data["customer_feedback"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if new_feedback.strip().lower() in existing.values:

                st.warning(
                    "This feedback already exists!"
                )

            else:

                X = data["customer_feedback"]

                y = data["sentiment"]

                valid = y.isin(["Positive", "Negative"])

                X = X[valid]

                y = y[valid]

                if len(X) >= 2 and y.nunique() >= 2:

                    model = Pipeline([
                        (
                            "tfidf",
                            TfidfVectorizer()
                        ),
                        (
                            "classifier",
                            LogisticRegression(
                                class_weight="balanced"
                            )
                        )
                    ])

                    model.fit(X, y)

                    prediction = model.predict(
                        [new_feedback]
                    )[0]

                else:

                    prediction = "Pending"

                numeric_ids = pd.to_numeric(
                    data["complaint_id"],
                    errors="coerce"
                )

                new_id = (
                    int(numeric_ids.max()) + 1
                    if numeric_ids.notna().any()
                    else 1
                )

                new_record = pd.DataFrame([{
                    "complaint_id": new_id,
                    "customer_feedback": new_feedback,
                    "category": "General",
                    "sentiment": prediction
                }])

                data = pd.concat(
                    [data, new_record],
                    ignore_index=True
                )

                data.to_csv(
                    data_file,
                    index=False
                )

                st.success(
                    "Feedback saved successfully!"
                )

                st.write(
                    f"Predicted Sentiment: {prediction}"
                )

                st.rerun()

        else:

            st.warning(
                "Please enter feedback."
            )


# ================= REPORTS =================

elif page == "Reports":

    st.header("📥 Customer Feedback Reports")

    st.write(
        "Download your customer feedback dataset "
        "for further analysis and reporting."
    )

    csv_data = data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Customer Report (CSV)",
        data=csv_data,
        file_name="Customer_Voice_AI_Report.csv",
        mime="text/csv",
        key="download_report"
    )

    st.subheader("📊 Report Summary")

    st.write(f"Total Feedback: {total_feedback}")

    st.write(f"Positive Feedback: {positive_count}")

    st.write(f"Negative Feedback: {negative_count}")

    st.write(f"Satisfaction Rate: {satisfaction:.1f}%")


# ================= FOOTER =================

st.markdown("---")

st.caption(
    "Customer Voice AI | Data Science | Machine Learning | Streamlit"
)
# ================= AI CATEGORY PREDICTION =================

st.markdown("---")

st.header("🏷️ AI Complaint Category Prediction")

st.write(
    "Enter customer feedback to predict its complaint category using Machine Learning."
)

category_feedback = st.text_area(
    "Enter customer complaint:",
    key="category_prediction_input"
)

if st.button("Predict Complaint Category", key="predict_category_btn"):

    if category_feedback.strip():

        X = data["customer_feedback"].astype(str)
        y = data["category"].astype(str).str.strip()

        valid = y.notna() & y.ne("") & y.str.lower().ne("nan")

        X = X[valid]
        y = y[valid]

        if len(X) >= 2 and y.nunique() >= 2:

            category_model = Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000))
            ])

            category_model.fit(X, y)

            prediction = category_model.predict([category_feedback])[0]

            st.success(f"Predicted Complaint Category: {prediction}")

        else:
            st.warning("Dataset needs at least two different categories.")

    else:
        st.warning("Please enter customer feedback.")
        st.markdown("""
<style>
textarea {
    background-color: white !important;
    color: black !important;
    border: 2px solid #1d4e89 !important;
    font-size: 18px !important;
}
</style>
""", unsafe_allow_html=True)
        # ================= CUSTOMER SATISFACTION INSIGHTS =================

st.markdown("---")

st.header("💡 Customer Satisfaction Insights")

sentiment_clean = data["sentiment"].astype(str).str.strip().str.title()

positive_rows = data[sentiment_clean == "Positive"]
negative_rows = data[sentiment_clean == "Negative"]

total_labeled = len(positive_rows) + len(negative_rows)

positive_rate = (
    len(positive_rows) / total_labeled * 100
    if total_labeled > 0
    else 0
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Feedback", total_labeled)

col2.metric("Customer Satisfaction", f"{positive_rate:.1f}%")

col3.metric("Negative Feedback", len(negative_rows))

st.markdown("---")

if not negative_rows.empty:

    st.subheader("⚠️ Areas Needing Improvement")

    negative_categories = (
        negative_rows["category"]
        .astype(str)
        .value_counts()
    )

    top_category = negative_categories.index[0]

    st.warning(
        f"Most common complaint category in negative feedback: {top_category}"
    )

    if "delivery" in top_category.lower():
        st.info("💡 Suggestion: Improve delivery speed and order tracking.")

    elif "quality" in top_category.lower():
        st.info("💡 Suggestion: Improve product quality checks.")

    elif "support" in top_category.lower():
        st.info("💡 Suggestion: Improve customer support response time.")

    elif "payment" in top_category.lower():
        st.info("💡 Suggestion: Review payment processing and refund issues.")

    else:
        st.info("💡 Suggestion: Review customer complaints and improve service.")

    st.subheader("Negative Feedback Examples")

    st.dataframe(
        negative_rows[["customer_feedback", "category"]].head(5),
        use_container_width=True
    )

else:

    st.success("No negative feedback found in the current dataset.")

if not positive_rows.empty:

    st.subheader("😊 Positive Feedback Examples")

    st.dataframe(
        positive_rows[["customer_feedback", "category"]].head(5),
        use_container_width=True
    )
    # ================= CUSTOMER FEEDBACK TRENDS =================

st.markdown("---")

st.header("📊 Customer Feedback Trends")

st.write("Explore customer feedback patterns using interactive charts.")

# Feedback by Category
st.subheader("📌 Feedback by Complaint Category")

category_counts = data["category"].value_counts()

st.bar_chart(category_counts)

# Positive vs Negative Feedback
st.subheader("😊 Positive vs Negative Feedback")

sentiment_counts = (
    data["sentiment"]
    .astype(str)
    .str.strip()
    .str.title()
    .value_counts()
)

st.bar_chart(sentiment_counts)

# Most Common Complaints
st.subheader("🔍 Most Common Customer Complaints")

top_categories = data["category"].value_counts().head(5)

st.dataframe(
    top_categories.reset_index(),
    use_container_width=True
)

# Category and Sentiment Analysis
st.subheader("📈 Sentiment Analysis by Category")

sentiment_category = pd.crosstab(
    data["category"],
    data["sentiment"]
)

st.bar_chart(sentiment_category)

st.success("Customer Feedback Trends Loaded Successfully!")
# ================= CUSTOMER FEEDBACK SEARCH & FILTER =================

st.markdown("---")

st.header("🔎 Customer Feedback Search & Filter")

st.write("Search customer feedback and filter records by sentiment or complaint category.")

# Search Box
search_text = st.text_input(
    "Search Feedback by Keyword",
    key="feedback_search_box"
)

# Sentiment Filter
sentiment_options = ["All"] + sorted(
    data["sentiment"].dropna().astype(str).unique().tolist()
)

selected_sentiment = st.selectbox(
    "Filter by Sentiment",
    sentiment_options,
    key="feedback_sentiment_filter"
)

# Category Filter
category_options = ["All"] + sorted(
    data["category"].dropna().astype(str).unique().tolist()
)

selected_category = st.selectbox(
    "Filter by Complaint Category",
    category_options,
    key="feedback_category_filter"
)

# Filter Dataset
filtered_data = data.copy()

if search_text.strip():
    filtered_data = filtered_data[
        filtered_data["customer_feedback"]
        .astype(str)
        .str.contains(search_text, case=False, na=False)
    ]

if selected_sentiment != "All":
    filtered_data = filtered_data[
        filtered_data["sentiment"].astype(str) == selected_sentiment
    ]

if selected_category != "All":
    filtered_data = filtered_data[
        filtered_data["category"].astype(str) == selected_category
    ]

# Display Results
st.subheader("📋 Filtered Customer Feedback")

st.metric("Matching Records", len(filtered_data))

st.dataframe(
    filtered_data,
    use_container_width=True,
    height=400
)

st.success("Search and Filter Feature Loaded Successfully!")
# ================= AUTOMATED CUSTOMER COMPLAINT SUMMARY =================

st.markdown("---")

st.header("📄 Automated Customer Complaint Summary")

st.write("Generate a summary of customer feedback and complaint patterns.")

# Total Complaints
total_complaints = len(data)

# Sentiment Counts
sentiment_summary = (
    data["sentiment"]
    .astype(str)
    .str.strip()
    .str.title()
    .value_counts()
)

positive_count = sentiment_summary.get("Positive", 0)
negative_count = sentiment_summary.get("Negative", 0)

# Category Counts
category_summary = data["category"].value_counts()

# KPI Cards
col1, col2, col3 = st.columns(3)

col1.metric("Total Feedback", total_complaints)

col2.metric("Positive Feedback", positive_count)

col3.metric("Negative Feedback", negative_count)

st.markdown("---")

# Sentiment Overview
st.subheader("😊 Customer Sentiment Overview")

st.write(f"Positive Feedback: {positive_count}")

st.write(f"Negative Feedback: {negative_count}")

if total_complaints > 0:

    satisfaction_rate = (positive_count / total_complaints) * 100

    st.metric(
        "Positive Feedback Percentage",
        f"{satisfaction_rate:.2f}%"
    )

# Top Complaint Categories
st.subheader("🏆 Top 3 Complaint Categories")

top_three = category_summary.head(3)

st.dataframe(
    top_three.reset_index(),
    use_container_width=True
)

# Automated Summary
st.subheader("📝 Automated Summary")

if not category_summary.empty:

    most_common_category = category_summary.index[0]

    st.info(
        f"""
        The dataset contains {total_complaints} customer feedback records.

        There are {positive_count} positive feedback records
        and {negative_count} negative feedback records.

        The most common complaint category is
        {most_common_category}.

        These insights can help businesses identify customer
        concerns and improve service quality.
        """
    )

# Download Summary
summary_text = f"""
CUSTOMER VOICE AI - CUSTOMER COMPLAINT SUMMARY

Total Feedback: {total_complaints}
Positive Feedback: {positive_count}
Negative Feedback: {negative_count}

Positive Feedback Percentage: {satisfaction_rate:.2f}%

Top Complaint Categories:
{top_three.to_string()}

Most Common Complaint Category:
{category_summary.index[0] if not category_summary.empty else "No Data"}
"""

st.download_button(
    label="📥 Download Complaint Summary",
    data=summary_text,
    file_name="Customer_Complaint_Summary.txt",
    mime="text/plain",
    key="download_complaint_summary"
)

st.success("Automated Complaint Summary Generated Successfully!")
# ================= BUSINESS RECOMMENDATIONS ENGINE =================

st.markdown("---")

st.header("📈 Business Recommendations Engine")

st.write(
    "Analyze customer complaints and generate data-driven business improvement recommendations."
)

negative_data = data[
    data["sentiment"].astype(str).str.strip().str.lower() == "negative"
]

if not negative_data.empty:

    negative_categories = negative_data["category"].value_counts()

    st.subheader("🚨 Main Customer Problem")

    main_problem = negative_categories.index[0]

    st.error(
        f"Most common negative feedback category: {main_problem}"
    )

    st.subheader("💡 Recommended Business Actions")

    recommendations = {
        "delivery": [
            "Improve delivery speed.",
            "Provide real-time order tracking.",
            "Monitor delayed shipments."
        ],
        "product quality": [
            "Improve product quality checks.",
            "Collect product defect reports.",
            "Review customer product complaints."
        ],
        "customer support": [
            "Improve customer support response time.",
            "Train support staff.",
            "Provide faster complaint resolution."
        ],
        "payment": [
            "Review payment processing issues.",
            "Improve refund processing speed.",
            "Provide clear payment status updates."
        ],
        "general": [
            "Review customer complaints regularly.",
            "Improve overall customer experience.",
            "Collect customer satisfaction feedback."
        ]
    }

    category_lower = str(main_problem).lower()

    matched_recommendations = recommendations.get(
        category_lower,
        recommendations["general"]
    )

    for recommendation in matched_recommendations:
        st.write("✅", recommendation)

    st.subheader("📊 Negative Complaint Distribution")

    st.bar_chart(negative_categories)

    st.subheader("📋 Negative Complaint Categories")

    st.dataframe(
        negative_categories.reset_index(),
        use_container_width=True
    )

else:

    st.success("No negative feedback found. Customer satisfaction looks positive!")

st.success("Business Recommendations Engine Loaded Successfully!")
# ================= MACHINE LEARNING MODEL EVALUATION =================

st.markdown("---")

st.header("🤖 Machine Learning Model Performance")

st.write(
    "Evaluate the performance of the Customer Sentiment Prediction model."
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Prepare Dataset
X = data["customer_feedback"].astype(str)

y = data["sentiment"].astype(str).str.strip().str.title()

valid = (
    X.notna()
    & X.str.strip().ne("")
    & y.isin(["Positive", "Negative"])
)

X = X[valid]
y = y[valid]

if len(X) >= 8 and y.nunique() == 2:

    class_counts = y.value_counts()

    if class_counts.min() >= 2:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        evaluation_model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000))
        ])

        evaluation_model.fit(X_train, y_train)

        y_pred = evaluation_model.predict(X_test)

        # Calculate Performance Metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        # Display Metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")

        col2.metric("Precision", f"{precision * 100:.2f}%")

        col3.metric("Recall", f"{recall * 100:.2f}%")

        col4.metric("F1 Score", f"{f1 * 100:.2f}%")

        # Confusion Matrix
        st.subheader("📊 Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=["Positive", "Negative"]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual Positive", "Actual Negative"],
            columns=["Predicted Positive", "Predicted Negative"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.bar_chart(cm_df)

        # Classification Report
        st.subheader("📋 Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            zero_division=0,
            output_dict=True
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        st.success("Machine Learning Model Evaluation Completed!")

        st.info(
            "Note: This evaluation uses a test dataset. "
            "Results may vary depending on dataset size and quality."
        )

    else:

        st.warning(
            "Please add at least 2 records for each sentiment class."
        )

else:

    st.warning(
        "The dataset needs at least 8 valid feedback records "
        "with both Positive and Negative sentiment labels."
    )