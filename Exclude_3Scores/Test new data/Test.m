clear all

%% Load trained model
load('trained_NN_Model.mat'); % FROM RegressionLearnerSession_Exclude

%% Read new data
T = readtable('New data_Exclude.xlsx');

%% Convert categorical variables
T.NetworkType = categorical(T.NetworkType);
T.Carrier     = categorical(T.Carrier);
T.City        = categorical(T.City);

%% Predict
PredictedMOS = trainedModel.predictFcn(T);

%% Save prediction
T.PredictedMOS = PredictedMOS;

%% Evaluate (optional)
RMSE = sqrt(mean((T.PredictedMOS - T.mobileVMOS).^2));
MAE  = mean(abs(T.PredictedMOS - T.mobileVMOS));
R2   = 1 - sum((T.PredictedMOS - T.mobileVMOS).^2) / ...
            sum((T.mobileVMOS - mean(T.mobileVMOS)).^2);

fprintf('RMSE = %.4f\n',RMSE);
fprintf('MAE  = %.4f\n',MAE);
fprintf('R²   = %.4f\n',R2);

%% Save results
writetable(T,'PredictionResults.xlsx');