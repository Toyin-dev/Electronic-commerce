import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("service_rating_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Ecommerce Service Prediction App", layout="centered")


st.title("💹 Ecommerce Classification App")
st.write(
    "Predict whether an ecommerce platform has a good service rating."
)


Platform = st.selectbox("Select Platform", ["Web", "Mobile"])
Delivery_time_Minutes = st.number_input("Delivery Time (Minutes)", min_value=0)
Product_Category = st.selectbox("Product Category", ["Electronics", "Clothing", "Groceries", "Books"])
Order_Value_INR = st.number_input("Order Value (INR)", min_value=0)
Service_Rating = st.slider("Service Rating", min_value=1, max_value=5)
Sentiment_Score = st.slider("Sentiment Score", min_value=0.0, max_value=1.0)

# Binary options
Delivery_Delay = st.radio("Was there a delivery delay?", ["No", "Yes"])
Refund_Requested = st.radio("Was a refund requested?", ["No", "Yes"])

Delivery_Delay_No = int(Delivery_Delay == "No")
Delivery_Delay_Yes = int(Delivery_Delay == "Yes")
Refund_Requested_No = int(Refund_Requested == "No")
Refund_Requested_Yes = int(Refund_Requested == "Yes")

# Customer Feedback (checkboxes)
Customer_Feedback_Delivery_person_was_rude = int(st.checkbox("Delivery person was rude."))
Customer_Feedback_Easy_to_order_loved_it = int(st.checkbox("Easy to order, loved it!"))
Customer_Feedback_Excellent_experience = int(st.checkbox("Excellent experience!"))
Customer_Feedback_Fast_delivery_great_service = int(st.checkbox("Fast delivery, great service!"))
Customer_Feedback_Good_quality_products = int(st.checkbox("Good quality products."))
Customer_Feedback_Horrible_experience_never_ordering_again = int(st.checkbox("Horrible experience, never ordering again."))
Customer_Feedback_Items_missing_from_order = int(st.checkbox("Items missing from order."))
Customer_Feedback_Not_fresh_disappointed = int(st.checkbox("Not fresh, disappointed."))
Customer_Feedback_Packaging_could_be_better = int(st.checkbox("Packaging could be better."))
Customer_Feedback_Quick_and_reliable = int(st.checkbox("Quick and reliable!"))
Customer_Feedback_Very_late_delivery_not_happy = int(st.checkbox("Very late delivery, not happy."))
Customer_Feedback_Very_satisfied_with_the_service = int(st.checkbox("Very satisfied with the service."))
Customer_Feedback_Wrong_item_delivered = int(st.checkbox("Wrong item delivered"))

# Create DataFrame




input_data = pd.DataFrame(
    {
        "Platform": [Platform],  # type: ignore
        "Delivery Time (Minutes)": [Delivery_time_Minutes], 
        "Product Category": [Product_Category],
        "Order Value (INR)": [Order_Value_INR],
        "Service Rating": [Service_Rating],
        "Sentiment Score": [Sentiment_Score],
        "Delivery Delay_No": [Delivery_Delay_No], 
        "Delivery Delay_Yes": [Delivery_Delay_Yes], 
        "Refund Requested_No": [Refund_Requested_No],
        "Refund Requested_Yes": [Refund_Requested_Yes], 
        "Customer Feedback_Delivery person was rude.": [Customer_Feedback_Delivery_person_was_rude],
        "Customer Feedback_Easy to order, loved it!": [Customer_Feedback_Easy_to_order_loved_it],
        "Customer Feedback_Excellent experience!": [Customer_Feedback_Excellent_experience],
        "Customer Feedback_Fast delivery, great service!": [Customer_Feedback_Fast_delivery_great_service],
        "Customer Feedback_Good quality products.": [Customer_Feedback_Good_quality_products],
        "Customer Feedback_Horrible experience, never ordering again.": [Customer_Feedback_Horrible_experience_never_ordering_again],
        "Customer Feedback_Items missing from order.": [Customer_Feedback_Items_missing_from_order],
        "Customer Feedback_Not fresh, disappointed.": [Customer_Feedback_Not_fresh_disappointed],
        "Customer Feedback_Packaging could be better.": [Customer_Feedback_Packaging_could_be_better],
        "Customer Feedback_Quick and reliable!": [Customer_Feedback_Quick_and_reliable],
        "Customer Feedback_Very late delivery, not happy.": [Customer_Feedback_Very_late_delivery_not_happy],
        "Customer Feedback_Very satisfied with the service.": [Customer_Feedback_Very_satisfied_with_the_service],
        "Customer Feedback_Wrong item delivered": [Customer_Feedback_Wrong_item_delivered]
    }
)


st.dataframe(input_data)

input_data.columns = input_data.columns.str.strip()

st.write("Scaler expects:", scaler.feature_names_in_)

scaled_features = scaler.transform(input_data)


if st.button("Predict Income"):
    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][1]

    if prediction == 1:
        st.success(f"✅ Predicted: Ecommerce Service Rating(Confidence: {probability:.2%})")
    else:
        st.warning(f"⚠️ Predicted: Ecommerce Service Rating (Confidence: {1 - probability:.2%})")