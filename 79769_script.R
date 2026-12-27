# Student employability: regression + classification (matricola 79769)
library(randomForest)

# 1. Load data and check structure / missing values
train <- read.csv("train_students.csv")
test <- read.csv("test_students.csv")
str(train)
print(colSums(is.na(train)))

# 2. Gender: change "M" to "Male" and "F" to "Female"
train$gender[train$gender == "M"] <- "Male"
train$gender[train$gender == "F"] <- "Female"
test$gender[test$gender == "M"] <- "Male"
test$gender[test$gender == "F"] <- "Female"

# 3. CGPA is stored as text: convert to numbers ("###" becomes NA)
train$cgpa <- as.numeric(train$cgpa)
test$cgpa <- as.numeric(test$cgpa)

# 4. Age above 40 is impossible (one value is 230000): set to NA
train$age[train$age > 40] <- NA
test$age[test$age > 40] <- NA

# 5. Random 90% training sample (seed = matricola)
set.seed(79769)
rows <- sample(nrow(train), round(0.9 * nrow(train)))
data <- train[rows, ]

# 6. Fill missing values with the median of the training sample
med <- median(data$cgpa, na.rm = TRUE)
data$cgpa[is.na(data$cgpa)] <- med
test$cgpa[is.na(test$cgpa)] <- med
med <- median(data$age, na.rm = TRUE)
data$age[is.na(data$age)] <- med
test$age[is.na(test$age)] <- med
med <- median(data$tenth_pct, na.rm = TRUE)
data$tenth_pct[is.na(data$tenth_pct)] <- med
test$tenth_pct[is.na(test$tenth_pct)] <- med
med <- median(data$twelfth_pct, na.rm = TRUE)
data$twelfth_pct[is.na(data$twelfth_pct)] <- med
test$twelfth_pct[is.na(test$twelfth_pct)] <- med
med <- median(data$communication_score, na.rm = TRUE)
data$communication_score[is.na(data$communication_score)] <- med
test$communication_score[is.na(test$communication_score)] <- med

# 7. Text columns become categories (factors)
data$gender <- factor(data$gender)
data$course <- factor(data$course)
data$college_tier <- factor(data$college_tier)
data$home_city <- factor(data$home_city)
data$hackathon_participation <- factor(data$hackathon_participation)
data$primary_skill <- factor(data$primary_skill)
data$placement_status <- factor(data$placement_status)

# 8. EDA: target histogram and scatterplot
png("plot1_target.png", 900, 450)
par(mfrow = c(1, 2))
hist(data$mock_interview_score, breaks = 40, col = "steelblue",
     main = "Mock interview score", xlab = "Score")
plot(data$technical_score, data$mock_interview_score, pch = 20,
     xlab = "Technical score", ylab = "Mock interview score")
dev.off()

# 9. EDA: correlation table and heatmap of the numeric columns
num_cols <- c("graduation_year", "age", "cgpa", "tenth_pct",
              "twelfth_pct", "active_backlogs", "internships",
              "projects", "certifications", "technical_score",
              "aptitude_score", "communication_score",
              "mock_interview_score")
cor_matrix <- round(cor(data[, num_cols]), 2)
print(cor_matrix)
png("plot2_correlation.png", 800, 800)
heatmap(cor_matrix, Rowv = NA, Colv = NA, scale = "none",
        margins = c(11, 11), main = "Correlation heatmap")
dev.off()

# 10. Regression data: remove targets that were filled with the mean
target_mean <- round(mean(train$mock_interview_score), 4)
filled <- round(data$mock_interview_score, 4) == target_mean
cat("Rows with mean-filled target removed:", sum(filled), "\n")
reg_data <- data[!filled, ]

# 11. Cap target outliers at the IQR fences
y <- reg_data$mock_interview_score
q1 <- quantile(y, 0.25)
q3 <- quantile(y, 0.75)
low <- q1 - 1.5 * (q3 - q1)
high <- q3 + 1.5 * (q3 - q1)
cat("Target outliers capped:", sum(y < low) + sum(y > high), "\n")
y[y < low] <- low
y[y > high] <- high
reg_data$mock_interview_score <- y

# 12. Remove ID and the other target from each modelling dataset
reg_data$student_id <- NULL
reg_data$placement_status <- NULL        # not allowed in regression
cls_data <- data
cls_data$student_id <- NULL
cls_data$mock_interview_score <- NULL    # not allowed in classification

# 13. Split each dataset: 80% train / 20% validation
r_rows <- sample(nrow(reg_data), round(0.8 * nrow(reg_data)))
c_rows <- sample(nrow(cls_data), round(0.8 * nrow(cls_data)))
reg_train <- reg_data[r_rows, ]
reg_valid <- reg_data[-r_rows, ]
cls_train <- cls_data[c_rows, ]
cls_valid <- cls_data[-c_rows, ]

# 14. Regression: linear model vs random forest (RMSE)
lm_model <- lm(mock_interview_score ~ ., data = reg_train)
rf_reg <- randomForest(mock_interview_score ~ ., data = reg_train,
                       ntree = 300, importance = TRUE)
actual <- reg_valid$mock_interview_score
lm_pred <- predict(lm_model, reg_valid)
rf_pred <- predict(rf_reg, reg_valid)
rmse_lm <- sqrt(mean((actual - lm_pred)^2))
rmse_rf <- sqrt(mean((actual - rf_pred)^2))
cat("RMSE linear:", round(rmse_lm, 3), "\n")
cat("RMSE random forest:", round(rmse_rf, 3), "\n")

# 15. Classification: logistic regression vs random forest (accuracy)
log_model <- glm(placement_status ~ ., data = cls_train,
                 family = binomial)
log_prob <- predict(log_model, cls_valid, type = "response")
log_pred <- ifelse(log_prob > 0.5, "Placed", "Not Placed")
rf_cls <- randomForest(placement_status ~ ., data = cls_train,
                       ntree = 300)
rf_cls_pred <- predict(rf_cls, cls_valid)
acc_log <- mean(log_pred == cls_valid$placement_status)
acc_rf <- mean(rf_cls_pred == cls_valid$placement_status)
cat("Accuracy logistic:", round(acc_log, 3), "\n")
cat("Accuracy random forest:", round(acc_rf, 3), "\n")
print(table(Predicted = log_pred,
            Actual = cls_valid$placement_status))

# 16. Plot: model comparison
png("plot3_models.png", 900, 450)
par(mfrow = c(1, 2))
barplot(c(Linear = rmse_lm, RandomForest = rmse_rf), col = "tan",
        main = "Regression RMSE (lower is better)")
barplot(c(Logistic = acc_log, RandomForest = acc_rf), col = "skyblue",
        ylim = c(0, 1), main = "Classification accuracy")
dev.off()

# 17. Plots: predicted vs actual, and random forest importance
png("plot4_pred_vs_actual.png", 600, 600)
plot(actual, lm_pred, pch = 20, xlab = "Actual", ylab = "Predicted",
     main = "Linear model: predicted vs actual")
abline(0, 1, col = "red", lwd = 2)
dev.off()
png("plot5_importance.png", 800, 600)
varImpPlot(rf_reg, type = 1, main = "Random forest importance")
dev.off()

# 18. Final models: linear regression (lowest RMSE) and logistic
#     regression (accuracy at least as high as the random forest,
#     and simpler to interpret). Refit on the full 90% sample.
final_reg <- lm(mock_interview_score ~ ., data = reg_data)
final_cls <- glm(placement_status ~ ., data = cls_data,
                 family = binomial)
test_score <- predict(final_reg, test)
test_prob <- predict(final_cls, test, type = "response")
test_status <- ifelse(test_prob > 0.5, "Placed", "Not Placed")

# 19. Save the prediction file (500 rows, original test order)
output <- data.frame(student_id = test$student_id,
                     pred_mock_interview_score = test_score,
                     pred_placement_status = test_status)
write.csv(output, "79769_prediction.csv", row.names = FALSE)
print(summary(output))
