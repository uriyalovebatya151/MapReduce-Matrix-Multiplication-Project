#include "MapReduceFramework.h"
#include <cstdio>
#include <string>
#include <array>
#include <unistd.h> 
#include <utility>


class Triple{
	private:
	int _i;
	int _j;
	int _k;
	public:
	Triple(int i, int j, int k): _i(i), _j(j), _k(k){}
	int get(int index) const{
		switch (index)
		{
		case 0:
			return _i;
		case 1:
			return _j;
		default:
			return _k;
		}
	}
};

class KIndexTriplet : public K1{
	public:
	const Triple matrix_indexes;
	KIndexTriplet(int i, int j, int k): matrix_indexes(i, j, k) {}
};

class VScalar : public V1 {
public:
	VScalar(int lhs, int rhs) : scalars(lhs, rhs) { }
	std::pair<int, int> scalars;
};

class VResult : public V2, public V3{
public:
	int _res;
	VResult(int res): _res(res){}
};


class KIndexPair : public K2, public K3{
public:
	int _i;
	int _j;
	KIndexPair(int i, int j) : _i(i), _j(j) { }
	virtual bool operator<(const K2 &other) const {
		return (_i < static_cast<const KIndexPair&> (other)._i)
			|| (_i == static_cast<const KIndexPair&> (other)._i
				&& _j < static_cast<const KIndexPair&> (other)._j);
	}
	virtual bool operator<(const K3 &other) const {
		return (_i < static_cast<const KIndexPair&> (other)._i)
			|| (_i == static_cast<const KIndexPair&> (other)._i
				&& _j < static_cast<const KIndexPair&> (other)._j);
	}
};

class CounterClient : public MapReduceClient {
public:
	void map(const K1* key, const V1* value, void* context) const {
		const KIndexTriplet * k1 =  static_cast<const KIndexTriplet*>(key);
		const VScalar *v1 = static_cast<const VScalar*> (value);
		
		KIndexPair* k2 = new KIndexPair(k1->matrix_indexes.get(0), k1->matrix_indexes.get(1));
		VResult* v2 = new VResult(v1->scalars.first * v1->scalars.second);
		usleep(150000);
		emit2(k2, v2, context);
	}
	

	virtual void reduce(const IntermediateVec* pairs, void* context) const {
		KIndexPair* k3 = new KIndexPair(static_cast<const KIndexPair*>(pairs->at(0).first)->_i,
		static_cast<const KIndexPair*>(pairs->at(0).first)->_j);
		int count = 0;
		for(const IntermediatePair& pair: *pairs) {
			count += static_cast<const VResult*>(pair.second)->_res;
			delete pair.first;
			delete pair.second;
		}
		VResult* v3 = new VResult(count);
		usleep(150000);
		emit3(k3, v3, context);
	}
};


int main(int argc, char** argv)
{
	CounterClient client;
	InputVec inputVec;
	OutputVec outputVec;

	VString s1("This string is full of characters");
	VString s2("Multithreading is awesome");
	VString s3("race conditions are bad");
	inputVec.push_back({nullptr, &s1});
	inputVec.push_back({nullptr, &s2});
	inputVec.push_back({nullptr, &s3});
	JobState state;
    JobState last_state={UNDEFINED_STAGE,0};
	JobHandle job = startMapReduceJob(client, inputVec, outputVec, 4);
	getJobState(job, &state);
    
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
	
	closeJobHandle(job);
	
	for (OutputPair& pair: outputVec) {
		char c = ((const KChar*)pair.first)->c;
		int count = ((const VCount*)pair.second)->count;
		printf("The character %c appeared %d time%s\n", 
			c, count, count > 1 ? "s" : "");
		delete pair.first;
		delete pair.second;
	}
	
	return 0;
}

