###########################################################################
#MAST6100 Final Project
#Dataset: Telco Customer churn
#Question: Which features predict churn, and how do standard models compare
#to deep learning when identifying at-risk customers?
###########################################################################

#Install and load packages
install.packages("randomForest","e1071","ggplot2","tidyr","h2o")
install.packages(c("RCurl", "jsonlite"))
options(timeout = 600)
install.packages("h2o", type = "source", 
                 repos = c("http://h2o-release.s3.amazonaws.com/h2o/latest_stable_R"))

library(randomForest)
library(e1071)
library(ggplot2)
library(tidyr)
library(h2o)


#Cleaning the data
churn_data <- read.csv("Telco-Customer-Churn.csv", stringsAsFactors = FALSE)

#Remove customerID because it is useless
if ("customerID" %in% names(churn_data)) {
  churn_data$customerID <- NULL
}

#Convert TotalCharges to numeric. Blank values become NA.
churn_data$TotalCharges <- as.numeric(trimws(churn_data$TotalCharges))
churn_data <- na.omit(churn_data)

#Remove rows with missing values.
churn_data <- na.omit(churn_data)

#Convert the response variable into a factor
churn_data$Churn <- factor(churn_data$Churn, levels = c("No", "Yes"))

#Proportion of customers in each class
cat("\nChurn class counts:\n")
print(table(churn_data$Churn))

cat("\nChurn class proportions:\n")
print(round(prop.table(table(churn_data$Churn)), 3))

cat("\nGenerating EDA Plots...\n")

#Plot 1: Class Imbalance (Bar Chart)
p1 <- ggplot(churn_data, aes(x = Churn, fill = Churn)) +
  geom_bar() +
  theme_minimal() +
  labs(title = "Distribution of Churn (Class Imbalance)", 
       y = "Count", x = "Churn Status") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick")) +
  theme(legend.position = "none")
print(p1)
ggsave("plot_1_class_imbalance.png", plot = p1, width = 6, height = 4, dpi = 300)

#Plot 2: Tenure vs Churn (Boxplot)
p2 <- ggplot(churn_data, aes(x = Churn, y = tenure, fill = Churn)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Tenure Distribution by Churn Status", 
       y = "Tenure (Months)", x = "Churn Status") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick")) +
  theme(legend.position = "none")
print(p2)
ggsave("plot_2_tenure_vs_churn.png", plot = p2, width = 6, height = 4, dpi = 300)

#Plot 3: Contract Type vs Churn (Stacked Bar)
p3 <- ggplot(churn_data, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  theme_minimal() +
  labs(title = "Churn Rate by Contract Type", 
       y = "Proportion", x = "Contract Type") +
  scale_fill_manual(values = c("No" = "steelblue", "Yes" = "firebrick"))
print(p3)
ggsave("plot_3_contract_vs_churn.png", plot = p3, width = 7, height = 4, dpi = 300)

#Train/Test Split (80/20)
set.seed(123)
train_index <- sample(seq_len(nrow(churn_data)), size = floor(0.8 * nrow(churn_data)))
train_data <- churn_data[train_index, ]
test_data  <- churn_data[-train_index, ]

#Setting up confusion matrices
evaluate_model <- function(predictions, actual, model_name) {
  predictions <- factor(predictions, levels = c("No", "Yes"))
  actual <- factor(actual, levels = c("No", "Yes"))
  
  cm <- table(Actual = actual, Predicted = predictions)
  
  #Extract values
  TN <- cm["No", "No"]
  FP <- cm["No", "Yes"]
  FN <- cm["Yes", "No"]
  TP <- cm["Yes", "Yes"]
  
  #Calculate metrics
  accuracy <- (TP + TN) / sum(cm)
  sensitivity <- if ((TP + FN) == 0) NA else TP / (TP + FN)
  specificity <- if ((TN + FP) == 0) NA else TN / (TN + FP)
  precision <- if ((TP + FP) == 0) NA else TP / (TP + FP)
  f1_score <- if (is.na(precision) || is.na(sensitivity) || (precision + sensitivity) == 0) NA else 2 * precision * sensitivity / (precision + sensitivity)
  
  #Print nicely formatted results
  cat("\n========================================\n")
  cat(model_name, "Results\n")
  cat("========================================\n")
  
  cat("Confusion Matrix (Rows = Actual, Cols = Predicted):\n")
  print(cm)
  
  cat("\nMetrics:\n")
  cat(sprintf("Accuracy:  %.4f\n", accuracy))
  cat(sprintf("Sensitivity (Recall): %.4f\n", sensitivity))
  cat(sprintf("Specificity: %.4f\n", specificity))
  cat(sprintf("Precision:   %.4f\n", precision))
  cat(sprintf("F1-Score:    %.4f\n", f1_score))
  
  return(data.frame(
    Model = model_name,
    Accuracy = accuracy,
    Sensitivity_Recall = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1_Score = f1_score
  ))
}

#First classification model: GLM
glm_model <- glm(Churn ~ ., data = train_data, family = binomial)
glm_probs <- predict(glm_model, newdata = test_data, type = "response")
glm_preds <- ifelse(glm_probs >= 0.5, "Yes", "No")
glm_results <- evaluate_model(glm_preds, test_data$Churn, "GLM (Logistic Regression)")

#Second model: Random Forest
set.seed(123)
rf_model <- randomForest(Churn ~ ., data = train_data, ntree = 500, importance = TRUE)
rf_preds <- predict(rf_model, newdata = test_data)
rf_results <- evaluate_model(rf_preds, test_data$Churn, "Random Forest")

#Random Forest Importance Plot
cat("\nGenerating Random Forest Importance Plot...\n")
importance_data <- as.data.frame(importance(rf_model))
importance_data$Variable <- rownames(importance_data)

p4 <- ggplot(importance_data, aes(x = reorder(Variable, MeanDecreaseGini), y = MeanDecreaseGini)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() + 
  labs(title = "Variable Importance (Random Forest)",
       subtitle = "Based on Mean Decrease in Gini Impurity",
       x = "Predictor Variables", y = "Importance Score") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 14), axis.text.y = element_text(size = 10))
print(p4)
ggsave("plot_4_rf_importance.png", plot = p4, width = 8, height = 6, dpi = 300)

#Third model: Support Vector Machine (SVM)
svm_model <- svm(Churn ~ ., data = train_data, kernel = "radial", scale = TRUE)
svm_preds <- predict(svm_model, newdata = test_data)
svm_results <- evaluate_model(svm_preds, test_data$Churn, "Support Vector Machine")

#Fourth model: Deep learning
#Convert the standard R dataframes into H2O frames
h2o.init(nthreads = -1)
train_h2o <- as.h2o(train_data)
test_h2o  <- as.h2o(test_data)

# Define the predictors(x) and the response(y)
y <- "Churn"
x <- setdiff(names(train_h2o), y)

#Train the Deep Learning model
set.seed(123)
dl_model <- h2o.deeplearning(
  x = x,
  y = y,
  training_frame = train_h2o,
  hidden = c(16),             
  epochs = 30,                
  activation = "Rectifier",   
  balance_classes = TRUE,     
  seed = 123
)

#Predict on the test data
dl_preds_h2o <- h2o.predict(dl_model, newdata = test_h2o)

#Extract just the predicted classes ("Yes" or "No")
dl_preds <- as.vector(dl_preds_h2o$predict)

#Evaluate the model 
dl_results <- evaluate_model(dl_preds, test_data$Churn, "Deep Learning (h2o)")

#Final comparison, table and plot

results <- rbind(glm_results, rf_results, svm_results, dl_results)
results[, -1] <- round(results[, -1], 4)

cat("\n========================================\n")
cat("FINAL MODEL COMPARISON\n")
cat("========================================\n")
print(results, row.names = FALSE)

#Save the CSV
write.csv(results, "churn_model_comparison.csv", row.names = FALSE)

#Plot 5: Model comparison chart
results_long <- pivot_longer(results, 
                             cols = c("Accuracy", "Sensitivity_Recall", "Specificity", "F1_Score"), 
                             names_to = "Metric", values_to = "Value")

p5 <- ggplot(results_long, aes(x = Model, y = Value, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(title = "Model Performance Comparison", 
       y = "Score", x = "Model") +
  theme(axis.text.x = element_text(angle = 15, hjust = 1))
print(p5)
ggsave("plot_5_model_comparison.png", plot = p5, width = 8, height = 5, dpi = 300)

