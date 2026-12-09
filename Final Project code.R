###########################################################################
#MAST6100 Final Project
#Dataset: Telco Customer churn
#Question: Which features predict churn, and how do standard models compare
#to deep learning when identifying at-risk customers?
###########################################################################

#Install and load packages
install.packages("randomForest","e1071","keras","ggplot2","tidyr")

library(randomForest)
library(e1071)
library(keras)
library(ggplot2)
library(tidyr)

#Cleaning the data
churn_data <- read.csv("Telco-Customer-Churn.csv", stringsAsFactors = FALSE)

# Remove customerID because it is useless
if ("customerID" %in% names(churn_data)) {
  churn_data$customerID <- NULL
}

# Convert TotalCharges to numeric. Blank values become NA.
churn_data$TotalCharges <- as.numeric(trimws(churn_data$TotalCharges))
churn_data <- na.omit(churn_data)

# Remove rows with missing values.
churn_data <- na.omit(churn_data)

# Convert the response variable into a factor
churn_data$Churn <- factor(churn_data$Churn, levels = c("No", "Yes"))

# Proportion of customers in each class
cat("\nChurn class counts:\n")
print(table(churn_data$Churn))

cat("\nChurn class proportions:\n")
print(round(prop.table(table(churn_data$Churn)), 3))

cat("\nGenerating EDA Plots...\n")

# Plot 1: Class Imbalance (Bar Chart)
p1 <- ggplot(churn_data, aes(x = Churn, fill = Churn)) +
  geom_bar() +
  theme_minimal() +
  labs(title = "Distribution of Churn (Class Imbalance)", 
       y = "Count", x = "Churn Status") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick")) +
  theme(legend.position = "none")
print(p1)
ggsave("plot_1_class_imbalance.png", plot = p1, width = 6, height = 4, dpi = 300)

# Plot 2: Tenure vs Churn (Boxplot)
p2 <- ggplot(churn_data, aes(x = Churn, y = tenure, fill = Churn)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Tenure Distribution by Churn Status", 
       y = "Tenure (Months)", x = "Churn Status") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick")) +
  theme(legend.position = "none")
print(p2)
ggsave("plot_2_tenure_vs_churn.png", plot = p2, width = 6, height = 4, dpi = 300)

# Plot 3: Contract Type vs Churn (Stacked Bar)
p3 <- ggplot(churn_data, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  theme_minimal() +
  labs(title = "Churn Rate by Contract Type", 
       y = "Proportion", x = "Contract Type") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick"))
print(p3)
ggsave("plot_3_contract_vs_churn.png", plot = p3, width = 7, height = 4, dpi = 300)
