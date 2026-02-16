import numpy as np
import heapq
import time
import matplotlib.pyplot as plt

goalSquare = [8, 1, 6, 3, 5, 7, 4, 9, 2]

def genSquare():
    numbers = np.arange(1, 10)
    np.random.shuffle(numbers)
    return numbers.tolist()

legalIndecies = {
    0: [1, 3],
    1: [0, 2, 4],
    2: [1, 5],
    3: [0, 4, 6],
    4: [1, 3, 5, 7],
    5: [2, 4, 8],
    6: [3, 7],
    7: [4, 6, 8],
    8: [5, 7]
}

def heuristic(state, goal):
    mDistance = 0
    for i in range(9):
        currTile = state[i]
        currPos = (i // 3, i % 3)
        goalIndex = goal.index(currTile)
        goalPos = (goalIndex // 3, goalIndex % 3)
        mDistance += abs(currPos[0] - goalPos[0]) + abs(currPos[1] - goalPos[1])
    return mDistance

def moves(state):
    possibleMoves = []
    seen = set()

    for i in range(9):

        for j in legalIndecies[i]:

            movedState = list(state)
            movedState[i], movedState[j] = movedState[j], movedState[i]
            moveTuple =tuple(movedState)
            if moveTuple not in seen:

                possibleMoves.append(moveTuple)
                seen.add(moveTuple)
    return possibleMoves


def reconstructPath(prev, curr):
    path = [curr]
    while curr in prev:
        curr = prev[curr]
        path.append(curr)
    path.reverse()
    return path

def Search(initial, goal, useHeuristic):
    initialTuple = tuple(initial)
    goalTuple = tuple(goal)
    
    counter = 0
    openSet = []
    initialHeurisitc = 0

    if useHeuristic:
        initialHeurisitc = heuristic(initial, goal)

    heapq.heappush(openSet, (initialHeurisitc, counter, initialTuple, 0))

    prev = {}
    gScore = {initialTuple: 0}
    nodesExplored = 0

    while openSet:
        _, _, current, currentGScore = heapq.heappop(openSet)
        if (current in gScore) and (currentGScore > gScore[current]):
            continue

        nodesExplored += 1

        if current == goalTuple:
            path = reconstructPath(prev, current)
            return path, nodesExplored, len(path) - 1
        
        possibleMoves = moves(current)
        for possibleMove in possibleMoves:
            possibleGScore = gScore[current] + 1

            if (possibleMove not in gScore) or possibleGScore < gScore[possibleMove]:
                prev[possibleMove] = current
                gScore[possibleMove] = possibleGScore

                if useHeuristic:
                    h = heuristic(list(possibleMove), goal)
                    fScore = possibleGScore + h
                else:
                    fScore = possibleGScore


                counter += 1
                heapq.heappush(openSet, (fScore, counter, possibleMove, possibleGScore))




# Run A*
timesAstar = 0
pathCostsAstar = 0
nodesExploredAstar = 0
pathLengthAstar = 0
numRuns = 10

for x in range(numRuns):
    initial = genSquare()
    startTime = time.perf_counter()
    pathAstar, nodesAstar, costAstar = Search(initial, goalSquare, useHeuristic=True)
    endTime = time.perf_counter()
    
    timesAstar += endTime - startTime
    pathCostsAstar += costAstar
    nodesExploredAstar += nodesAstar
    pathLengthAstar += len(pathAstar)

avgTimeAstar = timesAstar / numRuns
avgCostAstar = pathCostsAstar / numRuns
avgNodesAstar = nodesExploredAstar / numRuns

# Run UCS
timesUCS = 0
pathCostsUCS = 0
nodesExploredUCS = 0
pathLengthUCS = 0

for x in range(numRuns):
    initial = genSquare()
    startTime = time.perf_counter()
    pathUCS, nodesUCS, costUCS = Search(initial, goalSquare, useHeuristic=False)
    endTime = time.perf_counter()
    
    timesUCS += endTime - startTime
    pathCostsUCS += costUCS
    nodesExploredUCS += nodesUCS
    pathLengthUCS += len(pathUCS)

avgTimeUCS = timesUCS / numRuns
avgCostUCS = pathCostsUCS / numRuns
avgNodesUCS = nodesExploredUCS / numRuns


# Plots

labels = ['UCS', 'A*']

plt.figure()
plt.bar(labels, [avgNodesUCS, avgNodesAstar])
plt.title("Average Nodes Expanded")
plt.ylabel("Nodes")
plt.yscale('log')
plt.show()

plt.figure()
plt.bar(labels, [avgTimeUCS, avgTimeAstar])
plt.title("Average Execution Time")
plt.ylabel("Seconds")
plt.yscale('log')
plt.show()

plt.figure()
plt.bar(labels, [avgCostUCS, avgCostAstar])
plt.title("Average Path Cost")
plt.ylabel("Cost")
plt.yscale('log')
plt.show()