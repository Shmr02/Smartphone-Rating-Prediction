import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
import numpy as np

# Title of the Streamlit app
st.title("Interactive Phone Dataset Explorer with Random Forest Model")

# File uploader for custom dataset
uploaded_file = st.file_uploader("Upload your CSV file", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    # Load the default dataset if no file is uploaded
    df = pd.read_csv("C:/Users/Vinita/Downloads/CleanedDD_phone_dataset.csv")

# Display the first few rows of the dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Sidebar Filters
st.sidebar.header("Filters")

# Brand filter
brands = st.sidebar.multiselect("Select Brand(s)", options=df['brand'].unique(), default=df['brand'].unique())

# Price range filter
min_price, max_price = st.sidebar.slider("Select Price Range (INR)", 
                                         min_value=int(df['price (INR)'].min()), 
                                         max_value=int(df['price (INR)'].max()), 
                                         value=(int(df['price (INR)'].min()), int(df['price (INR)'].max())))

# RAM filter
min_ram, max_ram = st.sidebar.slider("Select RAM Range (GB)", 
                                     min_value=float(df['ram_gb'].min()), 
                                     max_value=float(df['ram_gb'].max()), 
                                     value=(float(df['ram_gb'].min()), float(df['ram_gb'].max())))

# Storage filter
min_storage, max_storage = st.sidebar.slider("Select Storage Range (GB)", 
                                             min_value=float(df['storage_gb'].min()), 
                                             max_value=float(df['storage_gb'].max()), 
                                             value=(float(df['storage_gb'].min()), float(df['storage_gb'].max())))

# Apply filters
df_filtered = df[(df['brand'].isin(brands)) & 
                (df['price (INR)'] >= min_price) & (df['price (INR)'] <= max_price) & 
                (df['ram_gb'] >= min_ram) & (df['ram_gb'] <= max_ram) & 
                (df['storage_gb'] >= min_storage) & (df['storage_gb'] <= max_storage)]

# Display filtered results
st.subheader("Filtered Results")
st.write(f"Showing {len(df_filtered)} phones")
st.dataframe(df_filtered)

# Download button for filtered dataset
st.download_button(label="Download Filtered Data as CSV",
                   data=df_filtered.to_csv(index=False).encode('utf-8'),
                   file_name='filtered_phone_data.csv',
                   mime='text/csv')

# Visualization Section
st.subheader("Visualizations")

# Tabs for different visualizations
tab1, tab2, tab3 = st.tabs(["Price vs Rating", "RAM vs Battery", "Custom Chart"])

with tab1:
    st.subheader("Price vs Rating")
    fig, ax = plt.subplots()
    ax.scatter(df_filtered['price (INR)'], df_filtered['rating'], alpha=0.7)

    # Fit a linear regression model for Price vs Rating
    X_price = df_filtered[['price (INR)']]
    y_rating = df_filtered['rating']
    reg = LinearRegression().fit(X_price, y_rating)
    line_x = np.linspace(X_price.min(), X_price.max(), 100)
    line_y = reg.predict(line_x.reshape(-1, 1))

    ax.plot(line_x, line_y, color='red')
    ax.set_xlabel("Price (INR)")
    ax.set_ylabel("Rating")
    ax.set_title("Price vs Rating of Phones with Line of Best Fit")
    st.pyplot(fig)

with tab2:
    st.subheader("RAM vs Battery Capacity")
    fig, ax = plt.subplots()
    ax.scatter(df_filtered['ram_gb'], df_filtered['battery_mAh'], alpha=0.7, color='orange')

    # Fit a linear regression model for RAM vs Battery Capacity
    X_ram = df_filtered[['ram_gb']]
    y_battery = df_filtered['battery_mAh']
    reg = LinearRegression().fit(X_ram, y_battery)
    line_x = np.linspace(X_ram.min(), X_ram.max(), 100)
    line_y = reg.predict(line_x.reshape(-1, 1))

    ax.plot(line_x, line_y, color='red')
    ax.set_xlabel("RAM (GB)")
    ax.set_ylabel("Battery Capacity (mAh)")
    ax.set_title("RAM vs Battery Capacity with Line of Best Fit")
    st.pyplot(fig)

with tab3:
    st.subheader("Custom Chart")
    x_axis = st.selectbox("Select X-axis", options=df_filtered.columns)
    y_axis = st.selectbox("Select Y-axis", options=df_filtered.columns)
    chart_type = st.selectbox("Select Chart Type", ["Scatter Plot", "Line Chart", "Bar Chart"])

    fig, ax = plt.subplots()
    if chart_type == "Scatter Plot":
        ax.scatter(df_filtered[x_axis], df_filtered[y_axis], alpha=0.7)
        
        # Fit a linear regression model if both axes are numeric
        if np.issubdtype(df_filtered[x_axis].dtype, np.number) and np.issubdtype(df_filtered[y_axis].dtype, np.number):
            X_custom = df_filtered[[x_axis]]
            y_custom = df_filtered[y_axis]
            reg = LinearRegression().fit(X_custom, y_custom)
            line_x = np.linspace(X_custom.min(), X_custom.max(), 100)
            line_y = reg.predict(line_x.reshape(-1, 1))
            ax.plot(line_x, line_y, color='red')
    elif chart_type == "Line Chart":
        ax.plot(df_filtered[x_axis], df_filtered[y_axis])
    elif chart_type == "Bar Chart":
        ax.bar(df_filtered[x_axis], df_filtered[y_axis])

    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.set_title(f"{chart_type} of {y_axis} vs {x_axis}")
    st.pyplot(fig)

# Random Forest Model Section
st.subheader("Random Forest Model")

# Select target variable for prediction
target = st.selectbox("Select Target Variable", options=['rating'])

# Prepare data for model training
X = df_filtered.drop(columns=[target])
y = df_filtered[target]
X = pd.get_dummies(X, drop_first=True)  # Handle categorical variables

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
st.write(f"Mean Squared Error on Test Data: {mse:.2f}")

# User input for prediction
st.subheader("Make a Prediction")
st.markdown("Fill in the details below to predict the **rating**:")

# Collecting user inputs
user_input = {}

# Price slider
user_input['price'] = st.slider("Price (INR)", min_value=0, max_value=100000, step=500, value=20000)

# Brand dropdown (dynamic from dataset)
#user_input['brand'] = st.selectbox("Select Brand", options=brands)

# Yes/No options for binary features
binary_features = ['dual_sim', '3g', '4g', '5g', 'volte', 'wifi', 'nfc']
for feature in binary_features:
    user_input[feature] = st.radio(f"Is {feature.replace('_', ' ')} supported?", options={1: "Yes", 0: "No"})

# RAM slider
user_input['ram_gb'] = st.slider("RAM (GB)", min_value=0, max_value=32, step=1, value=4)

# Battery slider
user_input['battery_mAh'] = st.slider("Battery (mAh)", min_value=1000, max_value=7000, step=100, value=4000)

# Processor GHz
user_input['processor_ghz'] = st.number_input("Processor Speed (GHz)", min_value=0.0, step=0.1, value=2.0)

# Display Inches
user_input['display_inches'] = st.slider("Display Size (inches)", min_value=4.0, max_value=7.0, step=0.1, value=6.0)

# Memory Card (Yes/No)
#user_input['memory_card'] = st.radio("Does it support a memory card?", options={1: "Supported", 0: "Not Supported", 2:"Hybrid"})


# Button to trigger prediction
if st.button("Predict Rating"):
    # Convert user inputs into DataFrame
    input_df = pd.DataFrame([user_input])
    
    # Preprocess the input to match the training data
    input_df = pd.get_dummies(input_df, drop_first=True)
    
    # Align the columns of input_df with the columns of X_train
    input_df = input_df.reindex(columns=X_train.columns, fill_value=0)
    
    # Make prediction
    prediction = model.predict(input_df)[0]  # Use the pre-trained model
    st.success(f"Predicted Rating: {prediction}")
