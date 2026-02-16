import numpy as np
import time
import itertools
import random
import matplotlib.pyplot as plt

def readTspFile(filename):
    cities = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                x, y = map(float, line.split())
                cities.append([x, y])
    return np.array(cities)


def calculateDistance(cities, city1Idx, city2Idx):
    city1 = cities[city1Idx]
    city2 = cities[city2Idx]
    return np.sqrt((city1[0] - city2[0])**2 + (city1[1] - city2[1])**2)


def calculateTourCost(cities, tour):
    cost = 0.0
    for i in range(len(tour)):
        city1 = tour[i]
        city2 = tour[(i + 1) % len(tour)]
        cost += calculateDistance(cities, city1, city2)
    return cost





def bruteForceTsp(cities):
    startTime = time.time()
    nCities = len(cities)
    firstCity = 0
    otherCities = list(range(1, nCities))
    bestTour = None
    bestCost = float('inf')
    for perm in itertools.permutations(otherCities):
        tour = [firstCity] + list(perm)
        cost = calculateTourCost(cities, tour)
        if cost < bestCost:
            bestCost = cost
            bestTour = tour
    executionTime = time.time() - startTime
    return bestTour, bestCost, executionTime




def simulatedAnnealingTsp(cities, maxIterations=10000, initialTemp=1000.0, coolingRate=0.995, minTemp=0.001):
    startTime = time.time()
    nCities = len(cities)
    currentTour = list(range(nCities))
    random.shuffle(currentTour)


    currentCost = calculateTourCost(cities, currentTour)
    bestTour = currentTour.copy()
    bestCost = currentCost

    history = {'iteration': [], 'temperature': [], 'currentCost': [], 'bestCost': [], 'randomWalk': []}
    temperature = initialTemp
    iteration = 0

    while iteration < maxIterations and temperature > minTemp:

        newTour = currentTour.copy()
        i, j = random.sample(range(nCities), 2)
        newTour[i], newTour[j] = newTour[j], newTour[i]
        newCost = calculateTourCost(cities, newTour)
        if newCost < currentCost:

            acceptProb = 1.0
        else:

            acceptProb = np.exp((currentCost - newCost) / temperature) if temperature > 0 else 0.0
        randomWalk = 0

        if random.random() < acceptProb:
            if newCost > currentCost:
                randomWalk = 1
            currentTour = newTour
            currentCost = newCost
            if currentCost < bestCost:
                bestTour = currentTour.copy()
                bestCost = currentCost


        # For plots 
        history['iteration'].append(iteration)
        history['temperature'].append(temperature)
        history['currentCost'].append(currentCost)
        history['bestCost'].append(bestCost)
        history['randomWalk'].append(randomWalk)


        temperature *= coolingRate
        iteration += 1
    executionTime = time.time() - startTime
    return bestTour, bestCost, executionTime, history



def showTourPlot(cities, tour, title, cost):

    plt.figure(figsize=(8, 6))
    plt.scatter(cities[:, 0], cities[:, 1], c='green', s=200, zorder=3, linewidths=2)
    for i, (x, y) in enumerate(cities):
        plt.annotate(f'{i}', (x, y), fontsize=12, ha='center', va='center', color='white')
    for i in range(len(tour)):
        city1 = tour[i]
        city2 = tour[(i + 1) % len(tour)]
        plt.plot([cities[city1][0], cities[city2][0]], [cities[city1][1], cities[city2][1]], 'b-', linewidth=2.5, alpha=0.7)
    plt.title(f"{title}\nCost: {cost:.4f}", fontsize=14)

    plt.xlabel('X')
    plt.ylabel('Y')

    plt.grid(True, alpha=0.3)
    plt.axis('equal')

    plt.tight_layout()
    plt.show()





#Main Execution

files = ['TSP1.txt', 'TSP2.txt', 'TSP3.txt', 'TSP4.txt']

for filename in files:
    print(f"{filename}")
    cities = readTspFile(filename)
    n = len(cities)
    
    if n <= 10:
        bfTour, bfCost, bfTime = bruteForceTsp(cities)
        print(f"BF: {bfCost:.6f} in {bfTime:.6f}s")
        bfResult = bfCost
    else:
        bfResult = None
    
    configs = [
        {'maxIterations': 5000, 'initialTemp': 1000.0, 'coolingRate': 0.995},
        {'maxIterations': 10000, 'initialTemp': 1000.0, 'coolingRate': 0.998},
        {'maxIterations': 15000, 'initialTemp': 1500.0, 'coolingRate': 0.999},
    ]
    
    bestMean = float('inf')
    bestConfig = None

    for config in configs:

        costs = []
        for run in range(10):
            tour, cost, execTime, history = simulatedAnnealingTsp(cities, **config)
            costs.append(cost)
        meanCost = np.mean(costs)

        if meanCost < bestMean:
            bestMean = meanCost
            bestConfig = config
    
    saTour, saCost, saTime, history = simulatedAnnealingTsp(cities, **bestConfig)


    print(f"SA: {saCost:.6f} in {saTime:.6f}s")
    

    # For report
    if filename == 'TSP4.txt':

        plt.figure(figsize=(10, 6))
        plt.plot(history['iteration'], history['temperature'], 'r-', linewidth=2)
        plt.xlabel('Iteration Index')
        plt.ylabel('Current Temperature')
        plt.title('Iteration Index vs Current Temperature')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        plt.figure(figsize=(10, 6))
        plt.plot(history['iteration'], history['currentCost'], 'b-', linewidth=2)
        plt.xlabel('Iteration Index')
        plt.ylabel("Current Tour's Cost")
        plt.title("Iteration Index vs Current Tour's Cost")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        plt.figure(figsize=(10, 6))
        plt.plot(history['iteration'], history['randomWalk'], 'o-', markersize=2, linewidth=0.5)
        plt.xlabel('Iteration Index')
        plt.ylabel('Random Walk Occurrence')
        plt.title('Iteration Index vs Random-Walk Occurrence')
        plt.ylim(-0.1, 1.1)
        plt.yticks([0, 1])
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        showTourPlot(cities, saTour, f"Output Tour - {filename}", saCost)