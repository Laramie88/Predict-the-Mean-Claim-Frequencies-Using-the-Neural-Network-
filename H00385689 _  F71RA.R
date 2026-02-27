##############################################################
# Author: Lim Fu Quan
# Date: 15 November 2025
#
# Coursework: F71RA – Machine Learning for Risk and Insurance 1
# File: coursework_code.R
#
# R version used:
#   R version 4.2.3 (2023-03-15 ucrt)
#
# Platform:
#   x86_64-w64-mingw32/x64
#   Running under: Windows 10 x64 (build 26200)
#
# Package dependencies (versions from sessionInfo()):
#   tensorflow 2.16.0 
#   reticulate 1.36.1 
#   magrittr 2.0.3 
#   ggbiplot 0.6.2 
#   cluster 2.1.4 
#   keras 2.15.0 
#   tidyverse 2.0.0 
#   readxl 1.4.3 
#   dplyr 1.1.4 
#   MASS 7.3.58.2 
#   readr 2.1.5 
    
# Aim of the script:
#   This script contains all R code used for:
#       • Part 2: Data cleaning and exploratory analysis 
#       • Part 3: PCA and PCR modelling
#       • Part 4: NN modelling for claim count
#
# Notes:
#   - All custom functions (e.g., MM_scaling, dev.loss) include comments
#     detailing their purpose, inputs and outputs.
#   - Built-in functions (princomp, BoxCoxTrans, keras layers etc.)
#     are briefly explained when used.
#   - All code is commented according to coursework requirements.
##############################################################




rm(list=ls()) 
library(ggbiplot)
library(tidyverse)
library(keras)
library(tensorflow)
library(dplyr)
library(readr)
library(reticulate)
library(ggplot2)
library(cluster)
library(readxl)
library(magrittr)
library(dplyr)
library(MASS)
getwd() 


# PART 2 – Data Cleaning and Exploratory Preprocessing
# Dataset: travel_insurance.xlsx
#
# Aim:
#   - Examine the raw data structure
#   - Clean and reformat the loss variable
#   - Detect and remove extreme outliers
#   - Apply a Box–Cox transformation to stabilize variance
#   - Generate categorical variables for gender and age groups


#2a Examine structure and summary of the dataset

travel_statistics <- read_excel("C:/Users/User/Downloads/travel_insurance (1).xlsx")
# Input : Excel dataset of travel insurance claims
# Output: Data frame 'travel' loaded into R
str(travel_statistics)
# Shows variable types to determine conversions needed.

summary(travel_statistics)
# Provides min/max/median/NA counts for cont. variables,
# and frequencies for categorical variables

head(travel_statistics)
tail(travel_statistics)

#2b– find extreme outliers
loss_data <- travel_statistics$loss

# range (max - min)
range_loss <- format(max(loss_data, na.rm = TRUE) - min(loss_data, na.rm = TRUE ), scientific = FALSE)
#na.rm argument mean remove NA value
#na.rm = TRUE make functions ignore missing values (NA) instead of returning NA 

# interquartile range (IQR)
iqr_loss <- IQR(loss_data, na.rm = TRUE)

# 0.5 and 99.5 percentiles
percentiles_loss <- quantile(loss_data, probs = c(0.005, 0.995), na.rm = TRUE)

# Extract thresholds
p0_5 <- percentiles_loss[1]
p99_5 <- percentiles_loss[2]

#Are there any obvious outliers? treshold method

# Identify outliers: below 0.5% or above 99.5%
percentile_outliers <- travel_statistics$loss < p0_5 | travel_statistics$loss > p99_5
outlier_values <- travel_statistics$loss[percentile_outliers]# Extract the outlier values
sort(round(outlier_values, 2))# Show them with 2 decimal places

#this marks which values are outliers. Specifically, it checks if each value is less than the
#lower bound or greater than the upper bound. If either condition is true, 
#the result is true  (meaning that value is an outlier); otherwise it’s false .


# Replace outliers with NA
travel_statistics$loss[percentile_outliers] <- NA
#percentile_outliers is a logical vector of the same length as travel_statistics$loss.
#It contains TRUE for rows where the loss value is considered an outlier.FALSE otherwise.
#travel_statistics$loss[percentile_outliers] selects only the rows that are TRUE.
#<- NA replaces those values with NA, effectively removing them from numeric calculations while keeping the row in the dataset.
#So after this operation:
#Outlier values are replaced with NA.
#Other values remain unchanged.

#check that the replacement worked by count NAs
sum(is.na(travel_statistics$loss))

#2c
# Keep only rows where loss is not NA (outliers removed) and rows with non-negative loss
cleaned_travel <- travel_statistics %>%
  filter(!is.na(loss) & loss >= 0)

nrow(cleaned_travel)
hist(cleaned_travel$loss, main = "Histogram of Original Loss(after removing negative loss and NA)", xlab = "Loss", col = "lightblue", breaks = 40)

#2d do Box-Cox
# Fit a simple intercept-only model
model <- lm(loss ~ 1, data = cleaned_travel)
#Creates a linear model (lm) with only an intercept (no predictor).Mathematically, it models:
#loss_i=𝛽_0+𝜖_i where 𝛽_0 is just the mean of all losses.The model’s residuals (𝜖_i) 
#represent deviations from the mean.Why it’s needed:
#Box–Cox requires a model to assess how transformations affect the normality of residuals.
#Since we only care about transforming loss, an intercept-only model is sufficient.

# Find the optimal lambda for Box–Cox transformation

# Box-Cox plot with CI
boxcox_result <- boxcox(
  model,
  lambda = seq(-2, 2,  0.01),
  plotit = TRUE,
  xlab = "Lambda (Power Transformation)",
  ylab = "Log-Likelihood"
)
title("Box-Cox Transformation with 95% CI")# Add a  title
#It tries λ (lambda) values between -2 and 2 in steps of 0.01.
#For each λ, it calculates the log-likelihood of the transformed data being normally distributed.
#plotit = TRUE draws a plot of log-likelihood vs. lambda, showing where the curve peaks.
#The λ (lambda) where the curve reaches its highest point is the one that makes 
#the data closest to a normal distribution.

# Find the lambda at maximum likelihood
lambda_max <- boxcox_result$x[which.max(boxcox_result$y)]
#boxcox_result$x → the list of λ (lambda) values tested
#boxcox_result$y → the corresponding log-likelihood values for each λ
#which.max(boxcox_result$y) This finds the position (index) of the largest value in the vector boxcox_result$y.
#boxcox_result$x[...]  use that index to find which λ value gave the maximum likelihood.
#If λ = 1 → no transformation (data already roughly normal)
#If λ = 0 → log transformation
#If λ < 0 → heavy right skew, strong compression of large values

cat("Optimal lambda for transformation:", lambda_max, "\n")

# Identify CI range (values above max - 0.5)
ci_range <- boxcox_result$x[boxcox_result$y >= max(boxcox_result$y) - 0.5]
cat("95% CI for lambda:", min(ci_range), "to", max(ci_range), "\n")

#Adds a new column loss_boxcox to your dataset.
cleaned_travel <- cleaned_travel %>%mutate(
    loss_boxcox = if (lambda_max == 0) log(loss) else (loss^lambda_max - 1) / lambda_max
  )
#If λ > 1 → stretches large values
#If 0 < λ < 1 → compresses right tail (common for skewed insurance losses)
#If λ = 0 → same as log(loss)
#Why it’s important:This step makes data closer to normal, stabilizes variance, and improves performance 
#in any models (regression, GLMs, etc.) build later.

hist(cleaned_travel$loss_boxcox, main = "Histogram of Box–Cox Transformed Loss", xlab = "Loss (Box–Cox)", col = "lightgreen", breaks = 40)

#2e – Create gender variable and compute summary statistics
# 1. Compute mean claim by gender (excluding NA)
# Mean of raw loss by gender (exclude NA genders)
mean_raw <- cleaned_travel %>%
  filter(!is.na(claimantGender)) %>%
  group_by(claimantGender) %>%
  summarise(mean_loss = mean(loss, na.rm = TRUE),
            .groups = "drop")

# Mean of Box–Cox transformed loss by gender (exclude NA genders)
mean_boxcox <- cleaned_travel %>%
  filter(!is.na(claimantGender)) %>%
  group_by(claimantGender) %>%
  summarise(mean_loss_boxcox = mean(loss_boxcox, na.rm = TRUE),
            .groups = "drop")

# Combine results into one table for comparison
mean_compare <- mean_raw %>%
  left_join(mean_boxcox, by = "claimantGender")

print(mean_compare)


#2f 
#Create a categorical variable for the age of the claimants, with the following
#groups:  under 25, from 26 to 35, from 36-42, from 43-72, and 72 above.

cleaned_travel <- cleaned_travel %>%
  # Exclude rows with missing ages
  filter(!is.na(claimantAge)) %>%
  mutate(
    age_group = cut(
      claimantAge,
      breaks = c(-Inf, 25, 35, 42, 72, Inf),   # updated breakpoints
      labels = c("≤25", "25-35", "36-42", "43-72", "> 72"),
      right = TRUE
      # right = TRUE means intervals include the right endpoint
      # Example: ( -Inf,25 ] includes age 25
    ),
    # Convert to ordered factor (no Unknown level)
    age_group = factor(
      age_group,
      levels = c("≤25", "25-35", "36-42", "43-72", "> 72"),
      ordered = TRUE
    )
  )

#Summary table for known age groups
age_summary <- cleaned_travel %>%
  group_by(age_group) %>%
  summarise(
    total_count = n(),
    .groups = "drop"
  )

print(age_summary)




# PART 3 – Principal Component Analysis (PCA) and Regression
# Dataset: property.xlsx
#
# Objectives:
#   - Investigate correlations among numeric predictor variables
#   - Perform PCA to reduce dimensionality
#   - Incorporate principal components as predictors in a linear regression model
#   - Estimate claim cost for a new policy using  fitted model

#3a
property_data <- read_excel("C:/Users/User/Downloads/property (1).xlsx")
# Input: Excel dataset of property insurance characteristics
# Output: Data frame 'property' loaded into R

# Basic structure and descriptive statistics to understand ranges and NA patterns.
str(property_data)
summary(property_data)
head(property_data)

# Compute correlation matrix
cor_matrix <- cor(property_data)

# Round to 4 decimal places
cor_matrix_4dp <- round(cor_matrix, 4)

# Print
print(cor_matrix_4dp)

#3b - PCA using princomp() 

# Keep only continuous predictors for PCA
pca_data <- property_data[, c("propertyVal", "propertyAge", "distance", "duration")]
#since claimCount is numeric (0–4), it’s a discrete count variable, not continuous.

# Perform PCA (scale data)
pca_result <- princomp(pca_data, cor = TRUE)

# Summary
summary(pca_result)

#  Loadings (weights of each variable on each PC)
round(pca_result$loadings[, 1:4], 3)  # first 3 PCs (80% variance)

# Center (mean of each variable before scaling)
pca_result$center

# Scale (standard deviation used for scaling)
pca_result$scale

# Number of observations used
pca_result$n.obs


#3c.

output_dir <- "C:/Users/User/Downloads/"

# Define PC pairs
pc_pairs <- list(c(1,2), c(1,3), c(2,3))

# biplot(): built-in R function; displays observations and variable loadings
# in the pair of principal components
# Standardized plotting loop
# Loop through each pair of principal components
for (pair in pc_pairs) {
  
  # Create PCA biplot with standardized settings
  p <- ggbiplot(
    pca_result,              # PCA result object to visualize
    choices       = pair,    # Which principal components to plot (e.g., PC1 vs PC2)
    var.axes      = TRUE,    # Show variable axes (loading vectors)
    varname.size  = 5,       # Size of variable labels
    varname.color = "red",   # Color of variable labels
    obs.scale     = 0.6,     # Scale factor for observations (points)
    var.scale     = 1,       # Scale factor for variable vectors
    circle        = TRUE,    # Draw correlation circle
    alpha         = 0.5      # Transparency of points (semi-transparent for clarity)
  ) +
    ggtitle(paste0("PCA Biplot: PC", pair[1], " vs PC", pair[2])) +  # Dynamic plot title
    theme_light(base_size = 14) +                                    # Use light theme with base font size
    theme(
      panel.grid.major = element_line(color = "gray85"),             # Light gray major grid lines
      panel.grid.minor = element_blank(),                            # Remove minor grid lines
      legend.position  = "none",                                     # Hide legend
      plot.title       = element_text(face = "bold", hjust = 0.5),   # Bold, centered plot title
      axis.title       = element_text(size = 13),                    # Axis title font size
      axis.text        = element_text(size = 11)                     # Axis tick label font size
    ) +
    coord_fixed()  # Fix aspect ratio so axes are comparable
  
  # Define filename for saving plot
  filename <- paste0("PCA_Biplot_PC", pair[1], "_vs_PC", pair[2], ".png")
  
  # Save plot to file
  ggsave(filename, plot = p, width = 8, height = 6, dpi = 300)
}

plot(pca_result$scores[,1], pca_result$scores[,2], 
     xlab="PC1", ylab="PC2", main="PCA Score Plot")
# Output: A two-dimensional PCA biplot

# 3D – Regression using selected PCs

# Select PC1 to PC3
pcr_data <- data.frame(PC1 = pca_result$scores[,1],
                       PC2 = pca_result$scores[,2],
                       PC3 = pca_result$scores[,3],
                       claimCost = property_data$claimCost)

# Fit linear regression using PCs
pcr_model <- lm(claimCost ~ PC1 + PC2 + PC3, data = pcr_data)

# Summary of model
summary(pcr_model)
# Summary of claimcost
summary(property_data$claimCost)
# Basic histogram of claimcost
hist(property_data$claimCost,
     main = "Histogram of Claim Cost",
     xlab = "Claim Cost",
     col = "skyblue",
     border = "white")


#3e calculation shown in the report

# PART 4 – Neural Network for Claim count (Poisson Model)
# Dataset: freMTPL2freq.csv
#
# Purpose:
#   - Prepare data for neural network modelling
#   - Apply min–max scaling and embedding for categorical variables
#   - Construct a Poisson neural network with exposure offset
#   - Train the network and evaluate deviance

#4a&b – Feature Scaling and Encoding  and Neural Network Architecture (Poisson Regression NN)

dat <- read_csv("C:\\Users\\User\\Downloads\\freMTPL2freq (1).csv")
# Input: French motor insurance frequency dataset.
# Output: Data frame 'dat' loaded.

# Display structure of the dataset
str(dat)

# Check the first few rows
head(dat)
tail(dat)

for(i in seq_along(dat)){
  #seq_along(dat)generates a sequence from 1 to the number of columns in dat
  
  if(is.character(dat[[i]])){
    #dat[[i]]selects the i‑th column of the data frame.
    #note:is.character(dat[i])  return FALSE because dat[i] is a data frame, not a vector.
    #is.character(dat[[i]]) correctly checks whether the column is of type character.
    
    dat[[i]] <- factor(dat[[i]])
    # if it is,  convert that column into a factor(categoricalvariable).
  }
}

dat$ClaimNb <- pmin(dat$ClaimNb, 4)
#- → For ClaimNb column, any value greater than 4 is replaced with 4.Ex: if a row had ClaimNb = 7, it becomes 4.

dat$Exposure <- pmin(dat$Exposure, 1)
#- → For Exposure column, any value greater than 1 is replaced with 1.
#Ex: if a row had Exposure = 1.5, it becomes 1.

## Learn Test Split 

#randomly selecting about 90% of your dataset rows to use as a training set
learn_idx <- sample(1:nrow(dat), round(0.9*nrow(dat)), replace = FALSE)

#round(0.9*nrow(dat)) calculates 90% of the dataset size (to the nearest integer)
#sample(..., replace = FALSE)randomly selects that many row indices without replacement (so no duplicates).

# learning sample index
learn <- dat[learn_idx, ]

test <- dat[-learn_idx, ]
#dat[-learn_idx, ] uses negative indexing, which means “take all rows except those in learn_idx.
#”so test becomes the remaining ~10% of  dataset — the set for testing.

n_l <- nrow(learn)
n_t <- nrow(test)

#To do: crate the following matrices
# - Design Matrix for continuous variables
# - Matrices for the categorical variables
# - Matrix for offset 

#min-max scaler
MM_scaling <- function(x){ 2*(x-min(x))/(max(x)-min(x)) - 1}
#continuous predictor after this scaling will  cause the model to judge the 
#importancce based on how each variable correlate with each other ,not on the size of the raw number

dat_NN <- data.frame(ClaimNb = dat$ClaimNb)
dat_NN$DriveAge <- MM_scaling(dat$DrivAge)
dat_NN$BonusMalus <- MM_scaling(dat$BonusMalus)
dat_NN$VehPower <- MM_scaling(as.numeric(dat$VehPower))
dat_NN$VehAge <- MM_scaling(as.numeric(dat$VehAge))
dat_NN$Density <- MM_scaling(dat$Density)
dat_NN$VehGas <- MM_scaling(as.integer(dat$VehGas))

## Learn/ Test data Split 

learn_NN <- dat_NN[learn_idx,]
test_NN <- dat_NN[-learn_idx,]
#learn_idx get from above

## 
#design matirx for learning / testing set include all continuos predictor
Design_learn <- as.matrix(learn_NN[ , -1])
Design_test <- as.matrix(test_NN[ ,-1])
#[, -1] removes the first column (the response/target variable).
#as.matrix() converts the predictors into a numeric matrix, which is the format most neural network packages in R expect.

# create seperate matrix for categoriacal variable and split by train/test data(Veh brand and region)
Br_learn <- as.matrix(as.integer(learn$VehBrand)) - 1 
Br_test <- as.matrix(as.integer(test$VehBrand)) - 1
#- Subtracting - 1 shifts the values so they start at 0 instead of 1 which is common 
#in ML frameworks that expect zero-based indexing.

Re_learn <- as.matrix(as.integer(learn$Region)) - 1
Re_test <- as.matrix(as.integer(test$Region)) - 1

Ar_learn <- as.matrix(as.integer(learn$Area)) - 1
Ar_test  <- as.matrix(as.integer(test$Area)) - 1
#- Subtracting - 1 shifts the values so they start at 0 instead of 1 which 
#is common in ML frameworks that expect zero-based indexing.


Vol_learn <- as.matrix(learn$Exposure)
Vol_test <- as.matrix(test$Exposure)
LogVol_learn <- log(Vol_learn)
LogVol_test <- log(Vol_test)

#extract the target variable for training/testing:
Y_learn <- as.matrix(learn_NN$ClaimNb)
Y_test <- as.matrix(test_NN$ClaimNb)

# ------------------ Step 2: Neural Network -------------------------------------------------------

# ------------------ Step 2.1: Hyperparameters initialization

q1 <- 32 # the dimension of the 1st hidden layer
q2 <- 24 # the dimension of the 2nd hidden layer
q3 <- 16 # the dimension of the 3rd hidden layer
qEmb <- 2 # the dimension of the embedded layer for "VehBrand" and "Region"

epochs <- 200 # number of epochs to train the model
batchsize <- 10000 # number of samples per gradient update,nnot that final batch may have smaller size of that epoch

# ------------------ Step 2.2: Input layer

# Input layer for continuous features
# DesignShape <- ncol(learn_NN) - 1 # the number of the continuous predictors

Design <- layer_input(shape = ncol(learn_NN) - 1, dtype = 'float32', name = 'Design')

# Input layer for categorical features

VehBrand <- layer_input(shape = 1, dtype = 'int32', name = 'VehBrand')
Region <- layer_input(shape = 1, dtype = 'int32', name = 'Region')
Area <- layer_input(shape = 1, dtype = 'int32', name = 'Area')

# Input layer for Exposure (as the offset)
LogVol <- layer_input(shape = 1, dtype = 'float32', name = 'LogVol')
Vol <- layer_input(shape = 1, dtype = 'float32', name = 'Vol')

# ------------------ Step 2.3: Embedding layer ----------------------------------------------------

# Create embedding layer for categorical predictors (dimension: qEmb = 2)

Br_ndistinct <- length(unique(learn$VehBrand)) # number of vehicle brands = 11
Re_ndistinct <- length(unique(learn$Region)) # number of regions = 21
Ar_ndistinct <- length(unique(learn$Area))  # e.g. 6 areas
# Vehicle Brand: 11 -> 2
# Region: 21 -> 2
# Areas : 6 ->  2 

# Embedding: maps brand index to low-dimensional numeric vector.
BrEmb = VehBrand %>%
  layer_embedding(input_dim = Br_ndistinct, output_dim = qEmb, input_length = 1, name = 'BrEmb') %>%
  layer_flatten(name = 'Br_flat')
ReEmb = Region %>%
  layer_embedding(input_dim = Re_ndistinct, output_dim = qEmb, input_length = 1, name = 'ReEmb') %>%
  layer_flatten(name = 'Re_flat')

ArEmb = Area %>%
  layer_embedding(input_dim = Ar_ndistinct, output_dim = qEmb, input_length = 1, name = 'ArEmb') %>%
  layer_flatten(name = 'Ar_flat')

#4b

# ------------------ Step 2.4: Main architecture and Output layer

# Main architecture with 3 hidden layers(Fully connected neural network)
Network <- list(Design, BrEmb, ReEmb, ArEmb) %>% layer_concatenate(name = 'concate') %>%
  # 1st hidden layer
  layer_dense(units = q1, activation = 'tanh', name = 'hidden1') %>%
  
  # 2nd hidden layer
  layer_dense(units = q2, activation = 'tanh', name = 'hidden2') %>%
  
  # 3rd hidden layer
  layer_dense(units = q3, activation = 'tanh', name = 'hidden3') %>%
  
  # provide one neuron in the output layer
  layer_dense(units = 1, activation = 'linear', name = 'Network')


# Output layer to combine the main architecture and the offset layer (Exposure)
# Define the layer separately
response_layer <- layer_dense(
# the input tensor (optional, often omitted),didn’t specify the first argument (object) 
#is fine — im just defining the layer. Later, will apply it to an input tensor when building the model
  
  units = 1,
  activation = "exponential",
  name = "Response",
  trainable = FALSE
)
# Add offset: μ = exp(η + log(Exposure))
# Fixed layer ensures μ = exp(η + logVol)
# mimics a Poisson GLM with exposure offset

# Apply it to  tensor
Response <- response_layer(Network + LogVol)

# Now set weights on the response_layer
set_weights(response_layer, list(array(1, dim = c(1, 1)), array(0, dim = c(1))))
#array(1, dim = c(1, 1))sets the kernel to a single weight equal to 1.
#array(0, dim = c(1)) sets the bias to 0.

#So effectively,  Response layer is just applying:y=exp(x* 1+0)=exp (x)to its input, with no learnable parameters.This mimics 
#a GLM link function (exponential link for Poisson regression).



# ------------------ Step 2.5: Model configuration and fitting

# Model assembly
model <- keras_model(inputs = c(Design, VehBrand, Region, Area, LogVol), outputs = c(Response))
#keras_model() acts like the “blueprint” or “circuit board” that connects the inputs through all intermediate layers to the output.So can think of this line as linking all the machine pieces together into one functional model. Before this, we had separate components (layers, tensors). After this, we have a complete model object that can be trained, evaluated, and used for prediction.

model$summary()
#ahow object header for your Keras model. It confirms the model exists, but it doesn’t print the architecture details. 


# Model configuration
model$compile(
  loss = "poisson",
  optimizer = "nadam"
)


t1 <- proc.time()
# t1 <- proc.time() is marking the start of training

# Train the model
fit <- model$fit(
  x = list(
    Design   = Design_learn,
    VehBrand = Br_learn,
    Region   = Re_learn,
    Area     = Ar_learn,
    LogVol   = LogVol_learn
  ),
  y = Y_learn,
  verbose = 1,
  epochs = as.integer(epochs),
  batch_size = as.integer(batchsize),
  validation_split = 0.2,
)

#here , weget the optimized weight paraeter and bias parameter

# visualize the training and validation loss curves to see how well the network is learning

# Get the training history
history <- as.data.frame(fit$history)

# Plot training loss
plot(history$loss, type = "l", col = "blue", lwd = 2,
     xlab = "Epoch", ylab = "Loss", main = "Training vs Validation Loss")

# Add validation loss
lines(history$val_loss, col = "red", lwd = 2)

legend("topright", legend = c("Training Loss", "Validation Loss"),
       col = c("blue", "red"), lwd = 2)

print(proc.time() - t1)
# t1 <- proc.time() is marking the start of training, and print(proc.time() - t1) at the end shows how long the model fitting took

# Predictions on train  sets
learn$nn0 <- as.vector(
  model$predict(
    list(
      Design   = Design_learn,
      VehBrand = Br_learn,
      Region   = Re_learn,
      Area     = Ar_learn,
      LogVol   = LogVol_learn
    )
  )
)

#produce the estimated mu(Predicted value of the expected claim numbers based on the predictors) for learning data

# Predictions on test sets

test$nn0 <- as.vector(
  model$predict(
    list(
      Design   = Design_test,
      VehBrand = Br_test,
      Region   = Re_test,
      Area     = Ar_test,
      LogVol   = LogVol_test
    )
  )
)

#produce the estimated mu(Predicted value of the expected claim numbers based on the predictors) for testing data

# Deviance loss function
dev.loss <- function(y, mu, density.func) {
  logL.tilde <- log(density.func(y, y))
  logL.hat   <- log(density.func(y, mu))
  2 * mean(logL.tilde - logL.hat)
}

# Compute deviance loss on training and test  data
dev.loss(y = learn$ClaimNb, mu = learn$nn0, dpois)

dev.loss(y = test$ClaimNb, mu = test$nn0, dpois)

