# ---------------------------
# Data Generation
# ---------------------------
set.seed(123)

n <- 50      # total samples
m <- 2       # number of predictors
sd <- 1      # standard deviation for clusters

# Means for the two clusters
mean1 <- rep(3, m)  # class 0
mean2 <- rep(7, m)  # class 1

# Generate clusters
cluster1 <- matrix(rnorm(n/2 * m, mean = mean1, sd = sd), ncol = m)
cluster2 <- matrix(rnorm(n/2 * m, mean = mean2, sd = sd), ncol = m)


# Combine clusters
X_raw <- rbind(cluster1, cluster2)
y <- c(rep(0, n/2), rep(1, n/2))


# ---------------------------
# Ensuring balanced dataset
# ---------------------------
class_counts <- table(y)
print(class_counts)

if (length(unique(class_counts)) == 1) {
  cat("✅ The number of observations for each cluster/class is equal.\n")
} else {
  cat("⚠️ The clusters/classes have unequal number of observations.\n")
}

# ---------------------------
# Check for non-overlapping clusters
# ---------------------------
center0 <- colMeans(X_raw[y==0, ])
center1 <- colMeans(X_raw[y==1, ])
dist_centers <- sqrt(sum((center0 - center1)^2))

max_within0 <- max(dist(X_raw[y==0, ]))
max_within1 <- max(dist(X_raw[y==1, ]))

cat("\nDistance between cluster centers:", round(dist_centers, 2), "\n")
cat("Maximum within-cluster distance for class 0:", round(max_within0, 2), "\n")
cat("Maximum within-cluster distance for class 1:", round(max_within1, 2), "\n")

# Check non-overlapping along all dimensions
overlap <- FALSE
for (j in 1:m) {
  if (max(cluster1[,j]) >= min(cluster2[,j])) {
    overlap <- TRUE
    break
  }
}

if (!overlap) {
  cat("✅ Clusters are non-overlapping and clearly separated.\n")
} else {
  cat("⚠️ Clusters may overlap.\n")
}

# ---------------------------
# Visualization (first 2 features)
# ---------------------------
plot(X_raw[,1], X_raw[,2], col = ifelse(y==0, "blue", "red"), pch=19,
     xlab="X1", ylab="X2", main="Cluster Visualization")
legend("topright", legend=c("Class 0","Class 1"), col=c("blue","red"), pch=19)

# ---------------------------
# Verification of linear separability
# ---------------------------
cat("\n=== Verification: Testing Linear Separability ===\n")
df_test <- data.frame(y = y, X_raw)
model <- glm(y ~ ., data = df_test, family = binomial)
predictions <- ifelse(predict(model, type = "response") > 0.5, 1, 0)
accuracy <- mean(predictions == y)
cat("Classification accuracy:", round(accuracy * 100, 2), "%\n")
cat("(High accuracy confirms linear separability)\n")

# ---------------------------
# IRLS (Newton–Raphson)
# ---------------------------


# Add intercept for IRLS
X <- cbind(1, X_raw)
num_params <- ncol(X)

beta <- rep(0, num_params)   # initial β
epsilon <- 1e-6
Nmax <- 100
lambda <- 1e-3

for (k in 1:Nmax) {
  z <- X %*% beta
  p_hat <- 1 / (1 + exp(-z))
  g_k <- t(X) %*% (y - p_hat)
  
  W <- diag(as.vector(p_hat * (1 - p_hat)))
  H_k <- - t(X) %*% W %*% X - lambda * diag(num_params)
  
  if (rcond(H_k) < 1e-12) stop("Hessian nearly singular")
  
  beta_new <- beta - solve(H_k, g_k)
  
  if (sqrt(sum((beta_new - beta)^2)) < epsilon) {
    beta <- beta_new
    cat("✅ IRLS Converged in", k, "iterations\n")
    break
  }
  
  beta <- beta_new
}

cat("\nFinal β coefficients:\n", paste(round(beta, 4), collapse = " "), "\n")

# ---------------------------
# Decision Boundary Visualization
# ---------------------------
plot(cluster1, col = "blue", pch = 19, xlim = range(X_raw[,1]), ylim = range(X_raw[,2]),
     xlab = "X1", ylab = "X2", main = "IRLS Decision Boundary")
points(cluster2, col = "red", pch = 19)

# Decision boundary: β0 + β1*x1 + β2*x2 = 0  => x2 = -(β0 + β1*x1)/β2
x_seq <- seq(min(X_raw[,1]), max(X_raw[,1]), length.out = 100)
y_boundary <- -(beta[1] + beta[2]*x_seq) / beta[3]
lines(x_seq, y_boundary, col = "black", lwd = 2)

legend("topright", legend = c("Class 0", "Class 1", "Boundary"),
       col = c("blue", "red", "black"), pch = c(19,19,NA), lty = c(NA,NA,1))



# ========================================================
# Logistic Regression IRLS — Regularized vs Unregularized
# ========================================================

# ---------------------------
# 1. Data Generation
# ---------------------------
set.seed(123)

n <- 50      # total samples
m <- 2       # number of predictors
sd <- 1      # standard deviation for clusters

# Means for the two clusters
mean1 <- rep(3, m)  # class 0
mean2 <- rep(7, m)  # class 1

# Generate clusters
cluster1 <- matrix(rnorm(n/2 * m, mean = mean1, sd = sd), ncol = m)
cluster2 <- matrix(rnorm(n/2 * m, mean = mean2, sd = sd), ncol = m)

# Combine clusters (Full Data)
X_raw_full <- rbind(cluster1, cluster2)
y_full <- c(rep(0, n/2), rep(1, n/2))

# Add intercept for IRLS (Full Data)
X_full <- cbind(1, X_raw_full)
num_params <- ncol(X_full)

# ----------------------------------------------------
# 2. Data Preparation: 80-20 Train-Test Split
# ----------------------------------------------------
set.seed(42)
n_total <- length(y_full)
train_indices <- sample(1:n_total, size = 0.8 * n_total)

X_train <- X_full[train_indices, ]
y_train <- y_full[train_indices]
X_train_raw <- X_raw_full[train_indices, ]

X_test <- X_full[-train_indices, ]
y_test <- y_full[-train_indices]

# ---------------------------
# 3. IRLS Function
# ---------------------------
irls_logistic <- function(X, y, lambda=0, max_iter=100, tol=1e-6) {
  p <- ncol(X)
  beta <- rep(0, p)
  beta_path <- matrix(0, nrow=max_iter, ncol=p)
  eps <- 1e-8
  
  for (i in 1:max_iter) {
    eta <- X %*% beta
    mu <- 1 / (1 + exp(-eta))
    mu <- pmax(pmin(mu, 1 - eps), eps)
    
    W <- diag(as.vector(mu * (1 - mu)))
    z <- eta + (y - mu) / (mu * (1 - mu))
    
    A <- t(X) %*% W %*% X + lambda * diag(c(0, rep(1, p-1))) + 1e-8*diag(p)
    b <- t(X) %*% W %*% z
    
    beta_new <- solve(A, b)
    beta_path[i,] <- beta_new
    
    if (all(!is.na(beta_new)) && max(abs(beta_new - beta)) < tol) {
      beta_path <- beta_path[1:i,]
      beta <- beta_new
      cat("✅ Converged in", i, "iterations (lambda =", lambda, ")\n")
      break
    }
    beta <- beta_new
  }
  
  return(list(beta=beta, path=beta_path))
}

# ----------------------------------------------------
# 4. Model Training (on 80% Training Data)
# ----------------------------------------------------
res_unreg <- irls_logistic(X_train, y_train, lambda=0)
res_reg   <- irls_logistic(X_train, y_train, lambda=0.5)  # was 5 before

beta_unreg <- res_unreg$beta
beta_reg   <- res_reg$beta
path_unreg <- res_unreg$path
path_reg   <- res_reg$path

cat("\n--- Final β Coefficients ---\n")
cat("Unregularized β:", paste(round(beta_unreg, 4), collapse = " "), "\n")
cat("Regularized β:", paste(round(beta_reg, 4), collapse = " "), "\n")

# ---------------------------
# 5. Decision Boundaries
# ---------------------------
x1_grid <- seq(min(X_train_raw[,1]), max(X_train_raw[,1]), length=100)
x2_unreg <- -(beta_unreg[1] + beta_unreg[2]*x1_grid) / beta_unreg[3]
x2_reg   <- -(beta_reg[1]   + beta_reg[2]*x1_grid) / beta_reg[3]

x2_unreg <- pmin(pmax(x2_unreg, min(X_train_raw[,2])), max(X_train_raw[,2]))
x2_reg   <- pmin(pmax(x2_reg, min(X_train_raw[,2])), max(X_train_raw[,2]))

plot(X_train_raw[,1], X_train_raw[,2],
     col=ifelse(y_train==1, "red", "blue"), pch=19,
     xlab="X1", ylab="X2", main="Decision Boundary: Unreg vs Reg")
lines(x1_grid, x2_unreg, col="black", lwd=2)
lines(x1_grid, x2_reg, col="green", lwd=2, lty=2)
legend("topright",
       legend=c("Class 1","Class 0","Unreg Boundary","Reg Boundary"),
       col=c("red","blue","black","green"), pch=c(19,19,NA,NA), lty=c(NA,NA,1,2))

# ---------------------------
# 6. Likelihood Contour with β Paths
# ---------------------------
nll <- function(b1, b2, b0, X, y) {
  eta <- b0 + X[,1]*b1 + X[,2]*b2
  p <- 1 / (1 + exp(-eta))
  p <- pmax(pmin(p, 1 - 1e-10), 1e-10)
  -sum(y*log(p) + (1-y)*log(1-p))
}

# Center contour grid around both unreg and reg solutions
center_b1 <- mean(c(beta_unreg[2], beta_reg[2]))
center_b2 <- mean(c(beta_unreg[3], beta_reg[3]))

b1_seq <- seq(center_b1 - 5, center_b1 + 5, length=100)
b2_seq <- seq(center_b2 - 5, center_b2 + 5, length=100)

z_mat <- outer(b1_seq, b2_seq, Vectorize(function(b1,b2) nll(b1,b2,beta_unreg[1], X_train_raw, y_train)))

contour(b1_seq, b2_seq, z_mat, nlevels=20,
        xlab=expression(beta[1]), ylab=expression(beta[2]),
        main="Path of β on Likelihood Contour")

lines(path_unreg[,2], path_unreg[,3], col="black", type="o", pch=19, lty=3)
lines(path_reg[,2], path_reg[,3], col="green", type="o", pch=17, cex=1.2, lwd=2, lty=3)
points(beta_unreg[2], beta_unreg[3], col="black", pch=19)
points(beta_reg[2], beta_reg[3], col="green", pch=17)
legend("topright", legend=c("Unreg Path","Reg Path"),
       col=c("black","green"), pch=c(19,17), lty=3)

# ====================================================================
# 7. Classification Accuracy (on Test Data)
# ====================================================================
calculate_accuracy <- function(X_test, y_test, beta) {
  p_test <- 1 / (1 + exp(-X_test %*% beta))
  predictions <- ifelse(p_test >= 0.5, 1, 0)
  mean(predictions == y_test)
}

acc_unreg <- calculate_accuracy(X_test, y_test, beta_unreg)
acc_reg <- calculate_accuracy(X_test, y_test, beta_reg)

cat("\n--- Classification Accuracy Assessment ---\n")
cat("Training size:", length(y_train), ", Test size:", length(y_test), "\n")
cat("Unregularized Model Accuracy:", round(acc_unreg * 100, 2), "%\n")
cat("Regularized Model Accuracy:", round(acc_reg * 100, 2), "%\n")


# ========================================================
# Logistic Regression IRLS - Outlier Analysis & Beta Path
# ========================================================


# ---------------------------
# 1. Data Generation (Initial Clean Data)
# ---------------------------
set.seed(123)
n <- 500      # total samples (500)
m <- 2       # number of predictors
sd <- 1.5    # INCREASED: Standard deviation increased to 1.5 for greater spread/overlap
mean1 <- rep(4, m)  # MOVED: Class 0 center moved from 3 to 4
mean2 <- rep(6, m)  # MOVED: Class 1 center moved from 7 to 6
cluster1 <- matrix(rnorm(n/2 * m, mean = mean1, sd = sd), ncol = m)
cluster2 <- matrix(rnorm(n/2 * m, mean = mean2, sd = sd), ncol = m)
X_raw_full <- rbind(cluster1, cluster2)
y_full <- c(rep(0, n/2), rep(1, n/2))
X_full <- cbind(1, X_raw_full)


# ---------------------------
# 2. Add Outliers (UPDATED: Multiple Outliers)
# ---------------------------
# Introduce multiple hard outliers to clearly break linear separation,
# causing the unregularized model to struggle more.
outliers <- matrix(c(4, 4,     # Outlier 1
                     5.5, 5.5, # Outlier 2
                     6.5, 6.5, # Outlier 3
                     2.5, 7.5, # NEW: Outlier 4 (Blue cluster point labeled Red)
                     7.5, 2.5),# NEW: Outlier 5 (Red cluster point labeled Blue)
                   ncol=2, byrow=TRUE)

y_outliers <- c(1, 0, 0, 1, 0) # NEW: Corresponding labels for 5 outliers


X_raw_outlier <- rbind(X_raw_full, outliers)
y_outlier <- c(y_full, y_outliers)

# Add intercept for the final outlier dataset
X_outlier <- cbind(1, X_raw_outlier)
n_total_outlier <- length(y_outlier)


# -------------------------------------------------------------------
# 3. Data Preparation: 80-20 Train-Test Split on Outlier Data
# -------------------------------------------------------------------
set.seed(42) # Set a seed for reproducible splitting
train_indices_out <- sample(1:n_total_outlier, size = 0.8 * n_total_outlier) # 80% for training

# Training Data (80%)
X_train <- X_outlier[train_indices_out, ]
y_train <- y_outlier[train_indices_out]
X_train_raw <- X_raw_outlier[train_indices_out, ]

# Test Data (20%)
X_test <- X_outlier[-train_indices_out, ]
y_test <- y_outlier[-train_indices_out]

# Visualize clusters with outliers (using only the Training Data)
plot(X_train_raw[,1], X_train_raw[,2], col=ifelse(y_train==1, "red", "blue"), pch=19,
     xlab="X1", ylab="X2", main="Training Data with Outliers (80%)")
legend("topright", legend=c("Class 1","Class 0"), col=c("red","blue"), pch=19)


# ---------------------------
# 4. IRLS Function (Unchanged)
# ---------------------------
irls_logistic <- function(X, y, lambda=0, max_iter=100, tol=1e-6) {
  p <- ncol(X)
  beta <- rep(0, p)
  beta_path <- matrix(0, nrow=max_iter, ncol=p)
  eps <- 1e-8
  
  for (i in 1:max_iter) {
    eta <- X %*% beta
    mu <- 1 / (1 + exp(-eta))
    mu <- pmax(pmin(mu, 1 - eps), eps)
    
    W <- diag(as.vector(mu * (1 - mu)))
    z <- eta + (y - mu) / (mu * (1 - mu))
    
    # Hessian matrix with L2 penalty on non-intercept terms
    A <- t(X) %*% W %*% X + lambda * diag(c(0, rep(1, p-1))) + 1e-8*diag(p)
    b <- t(X) %*% W %*% z
    beta_new <- solve(A, b)
    
    beta_path[i,] <- beta_new
    
    if (all(!is.na(beta_new)) && max(abs(beta_new - beta)) < tol) {
      beta_path <- beta_path[1:i,]
      beta <- beta_new
      cat("✅ Converged in", i, "iterations (lambda =", lambda, ")\n")
      break
    }
    beta <- beta_new
  }
  return(list(beta=beta, path=beta_path))
}


# ----------------------------------------------------
# 5. Re-run IRLS Training (on 80% Training Data)
# ----------------------------------------------------
# Models are trained exclusively on the 80% training set (X_train, y_train)
res_unreg <- irls_logistic(X_train, y_train, lambda=0)
res_reg   <- irls_logistic(X_train, y_train, lambda=5)

beta_unreg <- res_unreg$beta
beta_reg   <- res_reg$beta
path_unreg <- res_unreg$path
path_reg   <- res_reg$path

cat("\n--- Final β Coefficients (Trained on 80% Training Data with Outlier) ---\n")
cat("Unregularized β:", paste(round(beta_unreg, 4), collapse = " "), "\n")
cat("Regularized β:", paste(round(beta_reg, 4), collapse = " "), "\n")

# --- Linear Separability Check (using Unregularized β on Training Data) ---
# Convert 0/1 labels to -1/1 for the separation check: sign(y) * (X * beta) > 0
y_sign <- ifelse(y_train == 1, 1, -1)
# Calculate the prediction (the linear part of the model)
prediction_margin <- X_train %*% beta_unreg
# Check if every point's margin is positive (meaning it's on the correct side)
lin_sep <- all(y_sign * prediction_margin > 0)
cat("Training Data is Perfectly Linearly Separable by Unreg Model?", lin_sep, "\n")
# -------------------------------------------------------------------------

# ---------------------------
# 6. Decision Boundaries
# ---------------------------
# Plot against the training data
x1_grid <- seq(min(X_train_raw[,1]), max(X_train_raw[,1]), length=100)
x2_unreg <- -(beta_unreg[1] + beta_unreg[2]*x1_grid) / beta_unreg[3]
x2_reg   <- -(beta_reg[1]   + beta_reg[2]*x1_grid) / beta_reg[3]

x2_unreg <- pmin(pmax(x2_unreg, min(X_train_raw[,2])), max(X_train_raw[,2]))
x2_reg   <- pmin(pmax(x2_reg, min(X_train_raw[,2])), max(X_train_raw[,2]))

plot(X_train_raw[,1], X_train_raw[,2], col=ifelse(y_train==1, "red", "blue"), pch=19,
     xlab="X1", ylab="X2", main="Decision Boundary with Outliers (Unreg vs Reg)")
lines(x1_grid, x2_unreg, col="black", lwd=2)
lines(x1_grid, x2_reg, col="green", lwd=2, lty=2)
legend("topright", legend=c("Class 1","Class 0","Unreg Boundary","Reg Boundary"),
       col=c("red","blue","black","green"), pch=c(19,19,NA,NA), lty=c(NA,NA,1,2))

# ---------------------------
# 7. Likelihood Contour with β Paths
# ---------------------------
# Section skipped as requested by the user.

# ====================================================================
# 8. CLASSIFICATION ACCURACY ASSESSMENT (on 20% Test Data)
# This fulfills the final assessment requirement.
# ====================================================================

cat("\n--- Classification Accuracy Assessment (80-20 Split with Outliers) ---\n")

# ACCURACY FUNCTION
calculate_accuracy <- function(X_test, y_test, beta) {
  p_test <- 1 / (1 + exp(-X_test %*% beta))
  predictions <- ifelse(p_test >= 0.5, 1, 0)
  return(mean(predictions == y_test))
}

# CALCULATE ACCURACY ON TEST DATA (20%)
acc_unreg <- calculate_accuracy(X_test, y_test, beta_unreg)
acc_reg <- calculate_accuracy(X_test, y_test, beta_reg)

cat("Training size:", length(y_train), ", Test size:", length(y_test), "\n")
cat("Unregularized Model Accuracy:", round(acc_unreg * 100, 2), "%\n")
cat("Regularized Model Accuracy:", round(acc_reg * 100, 2), "%\n")




# -------------------------
# Plot likelihood contour + beta paths
# -------------------------
# Fixed intercept for the contour slice (choose unregularized intercept)
intercept_fixed <- beta_unreg[1]

# Extract paths (ensure they are matrices with columns: intercept, b1, b2)
# In your IRLS you stored path matrices as path_unreg / path_reg
path_u <- path_unreg
path_r <- path_reg

# If IRLS shortened paths to fewer rows than allocated, keep only non-zero rows:
trim_path <- function(path_mat) {
  # Remove any all-zero rows (if present) at the end
  nz <- apply(abs(path_mat), 1, sum) > 0
  return(path_mat[nz, , drop = FALSE])
}
path_u <- trim_path(path_u)
path_r <- trim_path(path_r)

# Choose grid ranges around the observed path values with a margin
all_b1 <- c(path_u[,2], path_r[,2], beta_unreg[2], beta_reg[2])
all_b2 <- c(path_u[,3], path_r[,3], beta_unreg[3], beta_reg[3])
b1_range <- seq(min(all_b1) - 1.0, max(all_b1) + 1.0, length.out = 150)
b2_range <- seq(min(all_b2) - 1.0, max(all_b2) + 1.0, length.out = 150)

# Compute log-likelihood surface at each (b1,b2) with intercept fixed
loglik_matrix <- matrix(NA, nrow = length(b1_range), ncol = length(b2_range))

for (i in seq_along(b1_range)) {
  for (j in seq_along(b2_range)) {
    beta_try <- c(intercept_fixed, b1_range[i], b2_range[j])
    eta <- X_train %*% beta_try
    mu  <- 1 / (1 + exp(-eta))
    # numeric stability
    mu <- pmax(pmin(mu, 1 - 1e-12), 1e-12)
    loglik_matrix[i, j] <- sum(y_train * log(mu) + (1 - y_train) * log(1 - mu))
  }
}

# Transpose/flip for correct orientation in contour()
z <- t(loglik_matrix)  # contour expects x across columns, y across rows
# Set up a nice color ramp and plot
filled.contour(
  x = b1_range, y = b2_range, z = z,
  color.palette = terrain.colors,
  xlab = expression(beta[1]), ylab = expression(beta[2]),
  main = "Log-likelihood Contours with IRLS β paths",
  plot.axes = {
    # default axes
    axis(1); axis(2)
    # Overlay training points for reference (optional)
    # points(cbind(path_u[,2], path_u[,3]), pch=19, col=rgb(0,0,0,0.2))
    # Add the beta-paths (unregularized: black solid; regularized: green dashed)
    # Ensure we only plot the columns corresponding to b1,b2
    lines(path_u[,2], path_u[,3], type = "b", pch = 21, bg = "black", col = "black", lwd = 2)
    lines(path_r[,2], path_r[,3], type = "b", pch = 22, bg = "white", col = "forestgreen", lty = 2, lwd = 2)
    # Mark starting and final points
    points(path_u[1,2], path_u[1,3], pch = 8, cex = 1.3, col = "black") # start unreg
    points(path_u[nrow(path_u),2], path_u[nrow(path_u),3], pch = 16, cex = 1.2, col = "black") # final unreg
    points(path_r[1,2], path_r[1,3], pch = 8, cex = 1.3, col = "forestgreen") # start reg
    points(path_r[nrow(path_r),2], path_r[nrow(path_r),3], pch = 16, cex = 1.2, col = "forestgreen") # final reg
    # Add legend
    legend("topright",
           legend = c("Unregularized path", "Regularized path", "Start", "Final"),
           col = c("black", "forestgreen", "black", "black"),
           pch = c(21, 22, 8, 16),
           pt.bg = c("black", "white", NA, NA),
           bty = "n")
  }
)



# ========================================================
# IRLS Logistic Regression — Multiple Scenarios Analysis
# ========================================================

set.seed(123)

# ---------------------------
# 1. IRLS Function (Unchanged)
# ---------------------------
irls_logistic <- function(X, y, lambda=0, max_iter=100, tol=1e-6) {
  p <- ncol(X)
  beta <- rep(0, p)
  beta_path <- matrix(0, nrow=max_iter, ncol=p)
  eps <- 1e-8
  
  for (i in 1:max_iter) {
    eta <- X %*% beta
    mu <- 1 / (1 + exp(-eta))
    mu <- pmax(pmin(mu, 1 - eps), eps)
    W <- diag(as.vector(mu * (1 - mu)))
    z <- eta + (y - mu) / (mu * (1 - mu))
    
    # Hessian matrix with L2 penalty on non-intercept terms
    A <- t(X) %*% W %*% X + lambda * diag(c(0, rep(1, p-1))) + 1e-8*diag(p)
    b <- t(X) %*% W %*% z
    beta_new <- solve(A, b)
    
    beta_path[i,] <- beta_new
    
    if (all(!is.na(beta_new)) && max(abs(beta_new - beta)) < tol) {
      beta_path <- beta_path[1:i,]
      beta <- beta_new
      break
    }
    beta <- beta_new
  }
  return(list(beta=beta, path=beta_path))
}

# ---------------------------
# 2. Dataset Generation Function (Unchanged)
# ---------------------------
generate_data <- function(n1, n2, m, mean_sep=4, sd=1) {
  mean0 <- rep(3, m)
  mean1 <- rep(3 + mean_sep, m)
  X0 <- matrix(rnorm(n1 * m, mean=mean0, sd=sd), ncol=m)
  X1 <- matrix(rnorm(n2 * m, mean=mean1, sd=sd), ncol=m)
  X_raw <- rbind(X0, X1)
  y <- c(rep(0, n1), rep(1, n2))
  X <- cbind(1, X_raw)  # intercept
  return(list(X_raw=X_raw, X=X, y=y))
}

# ---------------------------
# 3. Accuracy Function (NEW)
# ---------------------------
calculate_accuracy <- function(X_test, y_test, beta) {
  p_test <- 1 / (1 + exp(-X_test %*% beta))
  predictions <- ifelse(p_test >= 0.5, 1, 0)
  return(mean(predictions == y_test))
}

# ---------------------------
# 4. Scenario Runner (MODIFIED for 80/20 Split and Accuracy)
# ---------------------------
run_scenario <- function(n1, n2, m, label) {
  cat("\n============================\n")
  cat("Scenario:", label, "\n")
  
  # Generate full dataset
  full_data <- generate_data(n1, n2, m)
  
  # --- 80-20 Split ---
  n_total <- n1 + n2
  set.seed(42) # Fixed seed for reproducible split
  train_indices <- sample(1:n_total, size = 0.8 * n_total) # 80% for training
  
  # Training Data (80%)
  X_train <- full_data$X[train_indices, ]
  y_train <- full_data$y[train_indices]
  
  # Test Data (20%)
  X_test <- full_data$X[-train_indices, ]
  y_test <- full_data$y[-train_indices]
  
  # --- Train Model on 80% ---
  res <- irls_logistic(X_train, y_train)
  
  # --- Evaluate on 20% ---
  accuracy <- calculate_accuracy(X_test, y_test, res$beta)
  
  cat("Final β (Trained on 80%):\n")
  print(round(res$beta, 4))
  cat("Number of IRLS iterations:", nrow(res$path), "\n")
  cat("Test Set Accuracy (20%):", round(accuracy * 100, 2), "%\n")
  
  return(list(beta=res$beta, accuracy=accuracy))
}

# ---------------------------
# 5. Run All Scenarios
# ---------------------------

# (A) m = 2
# Small dataset, balanced (n=50)
res_2_small_bal <- run_scenario(25, 25, 2, "m=2, small, balanced (n=50)")

# Large dataset, balanced (n=500)
res_2_large_bal <- run_scenario(250, 250, 2, "m=2, large, balanced (n=500)")

# Small dataset, imbalanced (n=50, 40% / 60%)
res_2_small_imbal <- run_scenario(20, 30, 2, "m=2, small, imbalanced (n=50, 40%/60%)")

# Large dataset, imbalanced (n=500, 40% / 60%)
res_2_large_imbal <- run_scenario(200, 300, 2, "m=2, large, imbalanced (n=500, 40%/60%)")

# (B) m = 4 (m > 2)
# Small dataset, balanced (n=50)
res_4_small_bal <- run_scenario(25, 25, 4, "m=4, small, balanced (n=50)")

# Large dataset, balanced (n=500)
res_4_large_bal <- run_scenario(250, 250, 4, "m=4, large, balanced (n=500)")

# Small dataset, imbalanced (n=50, 40% / 60%)
res_4_small_imbal <- run_scenario(20, 30, 4, "m=4, small, imbalanced (n=50, 40%/60%)")

# Large dataset, imbalanced (n=500, 40% / 60%)
res_4_large_imbal <- run_scenario(200, 300, 4, "m=4, large, imbalanced (n=500, 40%/60%)")
