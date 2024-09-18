#ifdef _WIN32
#include <windows.h>
#define usleep(x) Sleep((x) / 1000)  // usleep takes microseconds, Sleep takes milliseconds
#else
#include <unistd.h>  // for non-Windows systems, usleep is available here
#endif



#include "MapReduceFramework.h"
#include <cstdio>
#include <string>
#include <array>
#include <unistd.h> 
#include <utility>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>


/**
 * MACROS
 */
#define NO_ARGS 1
#define READ_MATRIX_FROM_FILE 2


/**
 * Class representing a 3D coordinate (i, j, k), used as an input key in MapReduce.
 */
class MatrixIndex3D {
    private:
        int row, column, common_dim;
    public:
        MatrixIndex3D(int i, int j, int k) : row(i), column(j), common_dim(k) {}

        // Retrieves the value based on the index (0 for row, 1 for column, 2 for common_dim)
        int get(int index) const {
            switch (index) {
                case 0: return row;
                case 1: return column;
                default: return common_dim;
            }
        }
};

/**
 * MapReduce key class for the input phase (K1), representing a triplet of matrix indices (i, j, k).
 */
class MatrixKeyInput : public K1 {
    public:
        const MatrixIndex3D indexes;
        MatrixKeyInput(int i, int j, int k) : indexes(i, j, k) {}

        // Comparison is not required for K1 in this case
        virtual bool operator<(const K1 &other) const override {
            return false;
        }
};

/**
 * MapReduce value class for the input phase (V1), representing a pair of scalar values from matrices A and B.
 */
class MatrixScalarPair : public V1 {
    public:
        std::pair<int, int> scalars;
        MatrixScalarPair(int scalarA, int scalarB) : scalars(scalarA, scalarB) {}
};


/**
 * MapReduce value class for intermediate (V2) and output (V3) phases, storing the result of a partial multiplication.
 */
class MatrixResult : public V2, public V3 {
    public:
        int result;
        MatrixResult(int res) : result(res) {}
};


/**
 * MapReduce key class for intermediate (K2) and output (K3) phases, representing a matrix coordinate (i, j).
 */
class MatrixKeyIntermediate : public K2, public K3 {
    public:
        int row, column;

        MatrixKeyIntermediate(int i, int j) : row(i), column(j) {}

        // Comparison logic for sorting intermediate and output keys
        virtual bool operator<(const K2 &other) const override {
            const MatrixKeyIntermediate& otherKey = static_cast<const MatrixKeyIntermediate&>(other);
            return (row < otherKey.row) || (row == otherKey.row && column < otherKey.column);
        }

        virtual bool operator<(const K3 &other) const override {
            const MatrixKeyIntermediate& otherKey = static_cast<const MatrixKeyIntermediate&>(other);
            return (row < otherKey.row) || (row == otherKey.row && column < otherKey.column);
        }
};

/**
 * MapReduce client implementation for matrix multiplication.
 * The map phase computes partial products, and the reduce phase sums them up for each (i, j) coordinate.
 */
class MatrixMultiplicationClient  : public MapReduceClient {
public:
	 	/**
         * The map function receives a matrix index triplet (i, j, k) and scalar values from matrices A and B,
         * computes the partial product, and emits an intermediate key-value pair (i, j) -> partial product.
         */
        void map(const K1* key, const V1* value, void* context) const override {
            const MatrixKeyInput* keyInput = static_cast<const MatrixKeyInput*>(key);
            const MatrixScalarPair* valueInput = static_cast<const MatrixScalarPair*>(value);

            // Create the intermediate key (i, j) and value (partial product)
            MatrixKeyIntermediate* intermediateKey = new MatrixKeyIntermediate(
                keyInput->indexes.get(0), keyInput->indexes.get(1)
            );
            MatrixResult* intermediateValue = new MatrixResult(
                valueInput->scalars.first * valueInput->scalars.second
            );

            // Emit the intermediate key-value pair
            emit2(intermediateKey, intermediateValue, context);
        }



		/**
         * The reduce function receives all partial products for a specific matrix coordinate (i, j),
         * sums them up, and emits the final result for that coordinate.
         */
        void reduce(const IntermediateVec* pairs, void* context) const override {
            const MatrixKeyIntermediate* firstKey = static_cast<const MatrixKeyIntermediate*>(pairs->at(0).first);
            MatrixKeyIntermediate* resultKey = new MatrixKeyIntermediate(firstKey->row, firstKey->column);
            int sum = 0;

            // Sum all the partial products for this (i, j) coordinate
            for (const IntermediatePair& pair : *pairs) {
                sum += static_cast<const MatrixResult*>(pair.second)->result;
                delete pair.first;
                delete pair.second;
            }

			// Emit the final result for the coordinate (i, j)
            MatrixResult* resultValue = new MatrixResult(sum);
            emit3(resultKey, resultValue, context);
		}
};

/**
 * Read matrices from a file. The first line contains three integers: rows_A, columns_A, columns_B.
 * Matrix A follows with rows_A x columns_A elements, and Matrix B follows with columns_A x columns_B elements.
 */
bool readMatricesFromFile(const std::string& file_name, 
                          std::vector<std::vector<int>>& matrixA, 
                          std::vector<std::vector<int>>& matrixB) {
    std::ifstream input_file(file_name);
    if (!input_file.is_open()) {
        std::cerr << "Error opening the file." << std::endl;
        return false;
    }

    std::string line;
    // Read the first line which contains the dimensions
    std::getline(input_file, line);
    std::istringstream iss(line);
    int rows_A, cols_A, cols_B;
    iss >> rows_A >> cols_A >> cols_B;

    // Read Matrix A (rows_A x cols_A)
    matrixA.resize(rows_A, std::vector<int>(cols_A));
    for (int i = 0; i < rows_A; ++i) {
        std::getline(input_file, line);
        std::istringstream row_stream(line);
        for (int j = 0; j < cols_A; ++j) {
            row_stream >> matrixA[i][j];
        }
    }

    // Read Matrix B (cols_A x cols_B)
    matrixB.resize(cols_A, std::vector<int>(cols_B));
    for (int i = 0; i < cols_A; ++i) {
        std::getline(input_file, line);
        std::istringstream row_stream(line);
        for (int j = 0; j < cols_B; ++j) {
            row_stream >> matrixB[i][j];
        }
    }

    return true;
}


int main(int argc, char** argv) {
    std::vector<std::vector<int>> matrixA;
    std::vector<std::vector<int>> matrixB;

    // Check whether matrices are provided as input or should be read from a file
    if (argc == NO_ARGS) {
        // Use default matrices if no arguments are provided
        matrixA = {{1, 2, 7}, {3, 4, 8}};
        matrixB = {{5, 6}, {7, 8}, {9, 10}};
    } 
    else if (argc == READ_MATRIX_FROM_FILE) {
        std::string file_name = argv[1];
        if (!readMatricesFromFile(file_name, matrixA, matrixB)) {
            return EXIT_FAILURE;  // Exit if reading from file fails
        }
    } 
    else {
        std::cerr << "Usage: " << argv[0] << " [input_file]" << std::endl;
        return EXIT_FAILURE;
    }

    // Ensure matrix dimensions are compatible for multiplication (A columns == B rows)
    if (matrixA[0].size() != matrixB.size()) {
        std::cerr << "Incompatible matrix dimensions for multiplication.\n";
        return EXIT_FAILURE;
    }


	MatrixMultiplicationClient client;
	InputVec inputVec;
	OutputVec outputVec;

	 // Populate input vector for the MapReduce job: iterate over all i, j, k indices
    for (size_t i = 0; i < matrixA.size(); i++) {
        for (size_t j = 0; j < matrixB[0].size(); j++) {
            for (size_t k = 0; k < matrixA[0].size(); k++) {
                MatrixKeyInput* key = new MatrixKeyInput(i, j, k);
                MatrixScalarPair* value = new MatrixScalarPair(matrixA[i][k], matrixB[k][j]);
                inputVec.push_back({key, value});
            }
        }
    }
	
	// Start the MapReduce job
    JobState state;
    JobState last_state = {UNDEFINED_STAGE, 0};
    JobHandle job = startMapReduceJob(client, inputVec, outputVec, 4);
    
	while (state.stage != REDUCE_STAGE || state.percentage != 100.0)
	{
        if (last_state.stage != state.stage || last_state.percentage != state.percentage){
            printf("stage %d, %f%% \n", 
			state.stage, state.percentage);
        }
		usleep(100000);
        last_state = state;
		getJobState(job, &state);
	}
	printf("stage %d, %f%% \n", 
			state.stage, state.percentage);
	printf("Done!\n");

	// Close the job handle
	closeJobHandle(job);
	
	// Print the results of the matrix multiplication
    for (OutputPair& pair : outputVec) {
        const MatrixKeyIntermediate* key = static_cast<const MatrixKeyIntermediate*>(pair.first);
        int result = static_cast<const MatrixResult*>(pair.second)->result;
        printf("C[%d][%d] = %d\n", key->row, key->column, result);
        delete pair.first;
        delete pair.second;
    }
	
	return 0;
}

