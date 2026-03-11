#include "knn.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iomanip>

using namespace std;

DataPoint::DataPoint() : label("") {}

DataPoint::DataPoint(const vector<double>& features, const string& label) 
    : features(features), label(label) {}

const vector<double>& DataPoint::getFeatures() const {
    return features;
}

const string& DataPoint::getLabel() const {
    return label;
}

void DataPoint::setFeatures(const vector<double>& features) {
    this->features = features;
}

void DataPoint::setLabel(const string& label) {
    this->label = label;
}

int DataPoint::getFeatureCount() const {
    return static_cast<int>(features.size());
}

void DataPoint::addFeature(double feature) {
    features.push_back(feature);
}

void DataPoint::displayDataPoint() const {
    cout << "Label: " << label << ", Features: [";
    for (size_t i = 0; i < features.size(); ++i) {
        cout << features[i];
        if (i < features.size() - 1) cout << ", ";
    }
    cout << "]" << endl;
}

// ==================== EuclideanDistance Implementation ====================

double EuclideanDistance::calculate(const vector<double>& point1, const vector<double>& point2) const {
    if (point1.size() != point2.size()) {
        throw invalid_argument("Feature vectors must have the same dimension");
    }
    
    double sum = 0.0;
    for (size_t i = 0; i < point1.size(); ++i) {
        double diff = point1[i] - point2[i];
        sum += diff * diff;
    }
    
    return sqrt(sum);
}

string EuclideanDistance::getMetricName() const {
    return "Euclidean Distance";
}



double CosineSimilarity::calculate(const vector<double>& point1, const vector<double>& point2) const {
    if (point1.size() != point2.size()) {
        throw invalid_argument("Feature vectors must have the same dimension");
    }
    
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;
    
    for (size_t i = 0; i < point1.size(); ++i) {
        dotProduct += point1[i] * point2[i];
        norm1 += point1[i] * point1[i];
        norm2 += point2[i] * point2[i];
    }
    
    if (norm1 == 0.0 || norm2 == 0.0) {
        return 1.0; // Maximum distance when one vector is zero
    }
    
    double cosineSim = dotProduct / (sqrt(norm1) * sqrt(norm2));
    
    // Return 1 - cosine similarity as distance (0 = most similar, 2 = most dissimilar)
    return 1.0 - cosineSim;
}

string CosineSimilarity::getMetricName() const {
    return "Cosine Similarity";
}

// ==================== ManhattanDistance Implementation ====================

double ManhattanDistance::calculate(const vector<double>& point1, const vector<double>& point2) const {
    if (point1.size() != point2.size()) {
        throw invalid_argument("Feature vectors must have the same dimension");
    }
    
    double sum = 0.0;
    for (size_t i = 0; i < point1.size(); ++i) {
        sum += abs(point1[i] - point2[i]);
    }
    
    return sum;
}

string ManhattanDistance::getMetricName() const {
    return "Manhattan Distance";
}

// ==================== KNNClassifier Implementation ====================

KNNClassifier::KNNClassifier() : k(3) {
    distanceMetric = make_unique<EuclideanDistance>();
}

KNNClassifier::KNNClassifier(int k) : k(k) {
    if (k <= 0) {
        throw invalid_argument("K must be a positive integer");
    }
    distanceMetric = make_unique<EuclideanDistance>();
}

KNNClassifier::KNNClassifier(int k, unique_ptr<DistanceMetric> metric) : k(k) {
    if (k <= 0) {
        throw invalid_argument("K must be a positive integer");
    }
    if (!metric) {
        throw invalid_argument("Distance metric cannot be null");
    }
    distanceMetric = move(metric);
}

void KNNClassifier::fit(const vector<DataPoint>& data) {
    if (data.empty()) {
        throw invalid_argument("Training data cannot be empty");
    }
    
    trainingData = data;
    cout << "KNN model fitted with " << trainingData.size() << " data points." << endl;
}

vector<Neighbor> KNNClassifier::findKNearestNeighbors(const vector<double>& queryPoint) const {
    if (trainingData.empty()) {
        throw runtime_error("Model must be fitted before making predictions");
    }
    
    vector<Neighbor> neighbors;
    
    // Calculate distance to each training point
    for (const auto& dataPoint : trainingData) {
        double distance = distanceMetric->calculate(queryPoint, dataPoint.getFeatures());
        neighbors.emplace_back(dataPoint, distance);
    }
    
    // Sort by distance (ascending)
    sort(neighbors.begin(), neighbors.end());
    
    // Return only the k nearest neighbors
    int actualK = min(k, static_cast<int>(neighbors.size()));
    return vector<Neighbor>(neighbors.begin(), neighbors.begin() + actualK);
}

string KNNClassifier::predict(const vector<double>& queryPoint) const {
    vector<Neighbor> kNeighbors = findKNearestNeighbors(queryPoint);
    
    // Count frequency of each label among k nearest neighbors
    map<string, int> labelCounts;
    for (const auto& neighbor : kNeighbors) {
        labelCounts[neighbor.dataPoint.getLabel()]++;
    }
    
    // Find the label with maximum frequency
    string predictedLabel;
    int maxCount = 0;
    
    for (const auto& pair : labelCounts) {
        if (pair.second > maxCount) {
            maxCount = pair.second;
            predictedLabel = pair.first;
        }
    }
    
    return predictedLabel;
}

vector<string> KNNClassifier::predictMultiple(const vector<vector<double>>& queryPoints) const {
    vector<string> predictions;
    predictions.reserve(queryPoints.size());
    
    for (const auto& queryPoint : queryPoints) {
        predictions.push_back(predict(queryPoint));
    }
    
    return predictions;
}

void KNNClassifier::setK(int k) {
    if (k <= 0) {
        throw invalid_argument("K must be a positive integer");
    }
    this->k = k;
}

void KNNClassifier::setDistanceMetric(unique_ptr<DistanceMetric> metric) {
    if (!metric) {
        throw invalid_argument("Distance metric cannot be null");
    }
    distanceMetric = move(metric);
}

int KNNClassifier::getK() const {
    return k;
}

string KNNClassifier::getCurrentMetric() const {
    return distanceMetric ? distanceMetric->getMetricName() : "No metric set";
}

int KNNClassifier::getTrainingSize() const {
    return static_cast<int>(trainingData.size());
}

double KNNClassifier::calculateAccuracy(const vector<DataPoint>& testData) const {
    if (testData.empty()) {
        return 0.0;
    }
    
    int correctPredictions = 0;
    
    for (const auto& testPoint : testData) {
        string predictedLabel = predict(testPoint.getFeatures());
        if (predictedLabel == testPoint.getLabel()) {
            correctPredictions++;
        }
    }
    
    return static_cast<double>(correctPredictions) / testData.size();
}

void KNNClassifier::displayTrainingData() const {
    cout << "\n=== Training Data ===" << endl;
    cout << "Total data points: " << trainingData.size() << endl;
    cout << "Current K: " << k << endl;
    cout << "Distance Metric: " << getCurrentMetric() << endl;
    
    cout << "\nFirst 5 data points:" << endl;
    for (size_t i = 0; i < min(static_cast<size_t>(5), trainingData.size()); ++i) {
        cout << "Point " << i + 1 << " - ";
        trainingData[i].displayDataPoint();
    }
    
    if (trainingData.size() > 5) {
        cout << "... and " << trainingData.size() - 5 << " more data points." << endl;
    }
}

map<string, double> KNNClassifier::getSimilarityScores(const vector<double>& queryPoint) const {
    vector<Neighbor> kNeighbors = findKNearestNeighbors(queryPoint);
    
    map<string, vector<double>> labelDistances;
    
    // Group distances by label
    for (const auto& neighbor : kNeighbors) {
        labelDistances[neighbor.dataPoint.getLabel()].push_back(neighbor.distance);
    }
    
    map<string, double> similarityScores;
    
    // Calculate average similarity for each label
    for (const auto& pair : labelDistances) {
        double avgDistance = 0.0;
        for (double distance : pair.second) {
            avgDistance += distance;
        }
        avgDistance /= pair.second.size();
        
        // Convert distance to similarity score (smaller distance = higher similarity)
        // Using 1 / (1 + distance) to normalize
        similarityScores[pair.first] = 1.0 / (1.0 + avgDistance);
    }
    
    return similarityScores;
}

vector<pair<string, double>> KNNClassifier::getTopKSimilarLabels(const vector<double>& queryPoint) const {
    map<string, double> scores = getSimilarityScores(queryPoint);
    
    vector<pair<string, double>> sortedScores(scores.begin(), scores.end());
    
    // Sort by similarity score (descending)
    sort(sortedScores.begin(), sortedScores.end(), 
         [](const pair<string, double>& a, const pair<string, double>& b) {
             return a.second > b.second;
         });
    
    return sortedScores;
}