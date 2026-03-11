#ifndef KNN_H
#define KNN_H

#include <vector>
#include <string>
#include <map>
#include <memory>

using namespace std;

// DataPoint class to represent a single data point with features and label
class DataPoint {
private:
    vector<double> features;
    string label;

public:
    // Constructors
    DataPoint();
    DataPoint(const vector<double>& features, const string& label);
    
    // Getters
    const vector<double>& getFeatures() const;
    const string& getLabel() const;
    
    // Setters
    void setFeatures(const vector<double>& features);
    void setLabel(const string& label);
    
    // Utility methods
    int getFeatureCount() const;
    void addFeature(double feature);
    void displayDataPoint() const;
};

// Abstract base class for distance metrics
class DistanceMetric {
public:
    virtual ~DistanceMetric() = default;
    virtual double calculate(const vector<double>& point1, const vector<double>& point2) const = 0;
    virtual string getMetricName() const = 0;
};

// Euclidean Distance implementation
class EuclideanDistance : public DistanceMetric {
public:
    double calculate(const vector<double>& point1, const vector<double>& point2) const override;
    string getMetricName() const override;
};

// Cosine Similarity implementation (returns 1 - cosine_similarity as distance)
class CosineSimilarity : public DistanceMetric {
public:
    double calculate(const vector<double>& point1, const vector<double>& point2) const override;
    string getMetricName() const override;
};

// Manhattan Distance implementation
class ManhattanDistance : public DistanceMetric {
public:
    double calculate(const vector<double>& point1, const vector<double>& point2) const override;
    string getMetricName() const override;
};

// Structure to hold neighbor information
struct Neighbor {
    DataPoint dataPoint;
    double distance;
    
    Neighbor(const DataPoint& dp, double dist) : dataPoint(dp), distance(dist) {}
    
    // For sorting neighbors by distance
    bool operator<(const Neighbor& other) const {
        return distance < other.distance;
    }
};

// Main KNN Classifier class
class KNNClassifier {
private:
    int k;
    vector<DataPoint> trainingData;
    unique_ptr<DistanceMetric> distanceMetric;
    
    // Helper method to find k nearest neighbors
    vector<Neighbor> findKNearestNeighbors(const vector<double>& queryPoint) const;
    
public:
    // Constructors
    KNNClassifier();
    KNNClassifier(int k);
    KNNClassifier(int k, unique_ptr<DistanceMetric> metric);
    
    // Destructor
    ~KNNClassifier() = default;
    
    // Core methods
    void fit(const vector<DataPoint>& data);
    string predict(const vector<double>& queryPoint) const;
    vector<string> predictMultiple(const vector<vector<double>>& queryPoints) const;
    
    // Configuration methods
    void setK(int k);
    void setDistanceMetric(unique_ptr<DistanceMetric> metric);
    
    // Getters
    int getK() const;
    string getCurrentMetric() const;
    int getTrainingSize() const;
    
    // Utility methods
    double calculateAccuracy(const vector<DataPoint>& testData) const;
    void displayTrainingData() const;
    
    // Method to get similarity scores (useful for recommendation systems)
    map<string, double> getSimilarityScores(const vector<double>& queryPoint) const;
    
    // Method to get top K similar labels with their average distances
    vector<pair<string, double>> getTopKSimilarLabels(const vector<double>& queryPoint) const;
};

#endif // KNN_H