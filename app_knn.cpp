#include "knn.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <memory>
#include <map>
#include <set>
#include <algorithm>
#include <iomanip>
#include <limits>

using namespace std;

// Movie structure to hold movie information
struct Movie {
    string title;
    string genre;
    double rating;
    int userID;
    
    Movie() : title(""), genre(""), rating(0.0), userID(0) {}
    Movie(const string& t, const string& g, double r, int uid) 
        : title(t), genre(g), rating(r), userID(uid) {}
};

// Movie Recommendation System Class
class MovieRecommendationSystem {
private:
    vector<Movie> movieDatabase;
    map<int, vector<Movie>> userMovies;      // UserID -> Movies they've rated
    set<string> availableGenres;
    map<string, set<string>> genreMovies;    // Genre -> Set of movie titles
    KNNClassifier knn;
    
    void displayWelcome() {
        cout << "\n" << string(70, '=') << endl;
        cout << "🎬  WELCOME TO SMART MOVIE RECOMMENDATION SYSTEM  🎬" << endl;
        cout << string(70, '=') << endl;
        cout << "   Discover your next favorite movie using AI-powered KNN!" << endl;
        cout << string(70, '=') << "\n" << endl;
    }
    
public:
    MovieRecommendationSystem(int k = 5) : knn(k, make_unique<CosineSimilarity>()) {
        displayWelcome();
    }
    
    bool loadDataset(const string& filename) {
        ifstream file(filename);
        if (!file.is_open()) {
            cerr << "❌ Error: Cannot open dataset file '" << filename << "'" << endl;
            cerr << "   Please ensure the dataset.csv file is in the same directory." << endl;
            return false;
        }
        
        string line, header;
        getline(file, header); // Skip header line
        
        movieDatabase.clear();
        userMovies.clear();
        availableGenres.clear();
        genreMovies.clear();
        
        int lineCount = 0;
        while (getline(file, line)) {
            if (line.empty()) continue;
            lineCount++;
            
            stringstream ss(line);
            string userIDStr, title, genre, ratingStr;
            
            if (!getline(ss, userIDStr, ',')) continue;
            if (!getline(ss, title, ',')) continue;
            if (!getline(ss, genre, ',')) continue;
            if (!getline(ss, ratingStr)) continue;
            
            try {
                int userID = stoi(userIDStr);
                double rating = stod(ratingStr);
                
                Movie movie(title, genre, rating, userID);
                movieDatabase.push_back(movie);
                userMovies[userID].push_back(movie);
                availableGenres.insert(genre);
                genreMovies[genre].insert(title);
                
            } catch (const exception& e) {
                cout << "⚠️  Skipping malformed line " << lineCount << endl;
                continue;
            }
        }
        
        file.close();
        
        cout << "✅ Dataset loaded successfully!" << endl;
        cout << "   📊 Total ratings: " << movieDatabase.size() << endl;
        cout << "   👥 Total users: " << userMovies.size() << endl;
        cout << "   🎭 Total genres: " << availableGenres.size() << endl;
        cout << "   🎬 Unique movies: " << getTotalUniqueMovies() << endl;
        
        return true;
    }
    
    int getTotalUniqueMovies() const {
        set<string> uniqueMovies;
        for (const Movie& movie : movieDatabase) {
            uniqueMovies.insert(movie.title);
        }
        return static_cast<int>(uniqueMovies.size());
    }
    
    void displayGenres() {
        cout << "\n🎭 Available Movie Genres:" << endl;
        cout << string(50, '-') << endl;
        
        vector<string> genreList(availableGenres.begin(), availableGenres.end());
        sort(genreList.begin(), genreList.end());
        
        for (size_t i = 0; i < genreList.size(); ++i) {
            cout << setw(2) << i + 1 << ". " << setw(12) << left << genreList[i] 
                 << " (" << genreMovies[genreList[i]].size() << " movies)" << endl;
        }
        cout << endl;
    }
    
    vector<string> getPopularMoviesByGenre(const string& genre, int count = 5) {
        vector<pair<string, double>> movieRatings;
        map<string, vector<double>> titleToRatings;
        
        // Collect all ratings for each movie in this genre
        for (const Movie& movie : movieDatabase) {
            if (movie.genre == genre) {
                titleToRatings[movie.title].push_back(movie.rating);
            }
        }
        
        // Calculate average rating for each movie
        for (const auto& pair : titleToRatings) {
            double avgRating = 0.0;
            for (double rating : pair.second) {
                avgRating += rating;
            }
            avgRating /= pair.second.size();
            movieRatings.push_back({pair.first, avgRating});
        }
        
        // Sort by average rating (descending)
        sort(movieRatings.begin(), movieRatings.end(),
             [](const pair<string, double>& a, const pair<string, double>& b) {
                 return a.second > b.second;
             });
        
        vector<string> topMovies;
        for (int i = 0; i < min(count, static_cast<int>(movieRatings.size())); ++i) {
            topMovies.push_back(movieRatings[i].first);
        }
        
        return topMovies;
    }
    
    map<string, double> collectUserRatings() {
        map<string, double> userRatings;
        
        cout << "🌟 Let's learn about your movie preferences!" << endl;
        cout << "   Rate movies from 1.0 (hate it) to 5.0 (love it)" << endl;
        cout << "   Enter 0 to skip any movie you haven't seen" << endl;
        cout << string(60, '-') << endl;
        
        // Sample movies from different genres
        vector<string> selectedGenres;
        for (const string& genre : availableGenres) {
            selectedGenres.push_back(genre);
            if (selectedGenres.size() >= 6) break; // Limit to 6 genres
        }
        
        for (const string& genre : selectedGenres) {
            cout << "\n🎬 " << genre << " Movies:" << endl;
            cout << string(25, '-') << endl;
            
            vector<string> topMovies = getPopularMoviesByGenre(genre, 3);
            
            for (const string& movieTitle : topMovies) {
                cout << "Movie: " << movieTitle << endl;
                cout << "Your rating (1.0-5.0, 0 to skip): ";
                
                double rating;
                while (!(cin >> rating) || rating < 0 || rating > 5) {
                    cout << "❌ Invalid input! Please enter 0-5.0: ";
                    cin.clear();
                    cin.ignore(numeric_limits<streamsize>::max(), '\n');
                }
                
                if (rating >= 1.0 && rating <= 5.0) {
                    userRatings[movieTitle] = rating;
                    cout << "✅ Rated '" << movieTitle << "' as " 
                         << fixed << setprecision(1) << rating << "/5.0" << endl;
                } else {
                    cout << "⏭️  Skipped '" << movieTitle << "'" << endl;
                }
                cout << endl;
            }
        }
        
        cout << "📊 You've rated " << userRatings.size() << " movies. ";
        if (userRatings.size() >= 3) {
            cout << "Perfect! 🎯" << endl;
        } else {
            cout << "Consider rating a few more for better recommendations! 💡" << endl;
        }
        
        return userRatings;
    }
    
    void buildKNNModel() {
        vector<DataPoint> trainingData;
        
        // Create feature vectors for each user based on genre preferences
        for (const auto& userPair : userMovies) {
            int userID = userPair.first;
            const vector<Movie>& movies = userPair.second;
            
            // Calculate average rating per genre for this user
            map<string, vector<double>> genreRatings;
            for (const Movie& movie : movies) {
                genreRatings[movie.genre].push_back(movie.rating);
            }
            
            // Create feature vector: [avg_action, avg_animation, avg_comedy, ...]
            vector<double> features;
            for (const string& genre : availableGenres) {
                if (genreRatings.count(genre)) {
                    double avgRating = 0.0;
                    for (double rating : genreRatings[genre]) {
                        avgRating += rating;
                    }
                    avgRating /= genreRatings[genre].size();
                    features.push_back(avgRating);
                } else {
                    features.push_back(0.0); // No movies rated in this genre
                }
            }
            
            string userLabel = "User" + to_string(userID);
            trainingData.push_back(DataPoint(features, userLabel));
        }
        
        knn.fit(trainingData);
        cout << "\n🤖 AI model trained with " << trainingData.size() << " user profiles!" << endl;
    }
    
    vector<pair<string, double>> generateRecommendations(const map<string, double>& userRatings, int numRecs = 10) {
        // Build user's feature vector
        map<string, vector<double>> userGenreRatings;
        
        for (const auto& ratingPair : userRatings) {
            const string& movieTitle = ratingPair.first;
            double rating = ratingPair.second;
            
            // Find genre for this movie
            for (const Movie& movie : movieDatabase) {
                if (movie.title == movieTitle) {
                    userGenreRatings[movie.genre].push_back(rating);
                    break;
                }
            }
        }
        
        // Create feature vector matching the training data format
        vector<double> userFeatures;
        for (const string& genre : availableGenres) {
            if (userGenreRatings.count(genre)) {
                double avgRating = 0.0;
                for (double rating : userGenreRatings[genre]) {
                    avgRating += rating;
                }
                avgRating /= userGenreRatings[genre].size();
                userFeatures.push_back(avgRating);
            } else {
                userFeatures.push_back(0.0);
            }
        }
        
        // Find similar users
        vector<pair<string, double>> similarUsers = knn.getTopKSimilarLabels(userFeatures);
        
        cout << "\n🔍 Found users with similar taste:" << endl;
        for (size_t i = 0; i < min(size_t(3), similarUsers.size()); ++i) {
            cout << "   " << similarUsers[i].first 
                 << " (similarity: " << fixed << setprecision(2) 
                 << similarUsers[i].second << ")" << endl;
        }
        
        // Collect movie recommendations
        map<string, vector<double>> candidateMovies;
        set<string> userWatchedMovies;
        
        // Mark user's rated movies as watched
        for (const auto& ratingPair : userRatings) {
            userWatchedMovies.insert(ratingPair.first);
        }
        
        // Get recommendations from similar users
        for (const auto& similarUser : similarUsers) {
            string userLabel = similarUser.first;
            double similarity = similarUser.second;
            
            int userID = stoi(userLabel.substr(4)); // Extract ID from "UserX"
            
            if (userMovies.count(userID)) {
                for (const Movie& movie : userMovies[userID]) {
                    // Only recommend movies user hasn't seen
                    if (userWatchedMovies.find(movie.title) == userWatchedMovies.end()) {
                        double weightedScore = movie.rating * similarity;
                        candidateMovies[movie.title].push_back(weightedScore);
                    }
                }
            }
        }
        
        // Calculate final scores and create recommendations
        vector<pair<string, double>> recommendations;
        for (const auto& moviePair : candidateMovies) {
            const string& movieTitle = moviePair.first;
            const vector<double>& scores = moviePair.second;
            
            double avgScore = 0.0;
            for (double score : scores) {
                avgScore += score;
            }
            avgScore /= scores.size();
            
            recommendations.push_back({movieTitle, avgScore});
        }
        
        // Sort by score (descending)
        sort(recommendations.begin(), recommendations.end(),
             [](const pair<string, double>& a, const pair<string, double>& b) {
                 return a.second > b.second;
             });
        
        // Return top N recommendations
        if (recommendations.size() > numRecs) {
            recommendations.resize(numRecs);
        }
        
        return recommendations;
    }
    
    void displayRecommendations(const vector<pair<string, double>>& recommendations) {
        cout << "\n" << string(70, '=') << endl;
        cout << "🎯 YOUR PERSONALIZED MOVIE RECOMMENDATIONS" << endl;
        cout << string(70, '=') << endl;
        
        if (recommendations.empty()) {
            cout << "😔 No recommendations found. Try rating more diverse movies!" << endl;
            return;
        }
        
        cout << setw(4) << "Rank" << setw(35) << "Movie Title" 
             << setw(15) << "Genre" << setw(10) << "Score" << endl;
        cout << string(70, '-') << endl;
        
        for (size_t i = 0; i < recommendations.size(); ++i) {
            const string& movieTitle = recommendations[i].first;
            double score = recommendations[i].second;
            
            // Find genre for this movie
            string genre = "Unknown";
            for (const Movie& movie : movieDatabase) {
                if (movie.title == movieTitle) {
                    genre = movie.genre;
                    break;
                }
            }
            
            cout << setw(4) << i + 1 << setw(35) << movieTitle 
                 << setw(15) << genre 
                 << setw(10) << fixed << setprecision(2) << score << endl;
        }
        
        cout << string(70, '=') << endl;
        cout << "🌟 Happy watching! These movies match your taste profile! 🌟" << endl;
    }
    
    void exploreByGenre() {
        char choice;
        cout << "\n🔍 Would you like to explore movies by genre? (y/n): ";
        cin >> choice;
        
        if (choice == 'y' || choice == 'Y') {
            displayGenres();
            cout << "Enter genre name (or number): ";
            cin.ignore(); // Clear newline
            string input;
            getline(cin, input);
            
            string selectedGenre;
            
            // Check if input is a number
            try {
                int genreNum = stoi(input);
                vector<string> genreList(availableGenres.begin(), availableGenres.end());
                sort(genreList.begin(), genreList.end());
                
                if (genreNum >= 1 && genreNum <= static_cast<int>(genreList.size())) {
                    selectedGenre = genreList[genreNum - 1];
                }
            } catch (...) {
                // Input is not a number, try to match genre name
                for (const string& genre : availableGenres) {
                    string lowerGenre = genre;
                    string lowerInput = input;
                    transform(lowerGenre.begin(), lowerGenre.end(), lowerGenre.begin(), ::tolower);
                    transform(lowerInput.begin(), lowerInput.end(), lowerInput.begin(), ::tolower);
                    
                    if (lowerGenre == lowerInput) {
                        selectedGenre = genre;
                        break;
                    }
                }
            }
            
            if (!selectedGenre.empty()) {
                vector<string> topMovies = getPopularMoviesByGenre(selectedGenre, 10);
                
                cout << "\n🎬 Top " << selectedGenre << " Movies:" << endl;
                cout << string(40, '-') << endl;
                
                for (size_t i = 0; i < topMovies.size(); ++i) {
                    cout << setw(2) << i + 1 << ". " << topMovies[i] << endl;
                }
            } else {
                cout << "❌ Genre not found. Please check your input." << endl;
            }
        }
    }
    
    void run() {
        // Step 1: Load dataset
        if (!loadDataset("dataset.csv")) {
            cout << "\n💡 Make sure dataset.csv is in your project directory!" << endl;
            return;
        }
        
        // Step 2: Get user preferences
        map<string, double> userRatings = collectUserRatings();
        
        if (userRatings.empty()) {
            cout << "\n❌ No ratings provided. Cannot generate recommendations." << endl;
            exploreByGenre();
            return;
        }
        
        // Step 3: Train KNN model
        buildKNNModel();
        
        // Step 4: Generate recommendations
        vector<pair<string, double>> recommendations = generateRecommendations(userRatings);
        
        // Step 5: Display results
        displayRecommendations(recommendations);
        
        // Step 6: Optional genre exploration
        exploreByGenre();
        
        cout << "\n🎬 Thank you for using Smart Movie Recommendations! 🎬" << endl;
    }
};

int main() {
    try {
        // Create movie recommendation system with K=5 neighbors
        MovieRecommendationSystem system(5);
        
        // Run the complete recommendation process
        system.run();
        
    } catch (const exception& e) {
        cerr << "\n❌ Error: " << e.what() << endl;
        return 1;
    }
    
    return 0;
}